"""NatNet receiver and OptiTrack-to-Unreal transforms; no flight commands."""
from collections import deque
import json
import math
import socket
import struct
import threading
import time

import numpy as np
from clock_sync import NatNetClock

# OptiTrack metres (left, up, forward) -> Unreal cm (forward, right, up).
OPTI_TO_UE = np.array([[0., 0., 1.], [-1., 0., 0.], [0., 1., 0.]])
OPTICAL_TO_BODY = np.diag([-1., -1., 1.])


def quaternion_matrix(q):
    q = np.asarray(q, dtype=float)
    norm = np.linalg.norm(q)
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("Invalid rigid-body quaternion")
    x, y, z, w = q / norm
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def interpolate_quaternion(a, b, weight):
    a, b = np.asarray(a), np.asarray(b)
    a, b = a/np.linalg.norm(a), b/np.linalg.norm(b)
    dot = float(np.dot(a, b))
    if dot < 0:
        b, dot = -b, -dot
    if dot > .9995:
        q = a + weight*(b-a)
        return q / np.linalg.norm(q)
    theta = math.acos(np.clip(dot, -1., 1.))
    return (math.sin((1-weight)*theta)*a + math.sin(weight*theta)*b)/math.sin(theta)


def camera_in_unreal(position, quaternion, offset):
    rotation = quaternion_matrix(quaternion)
    optical_world = rotation @ OPTICAL_TO_BODY
    camera_world = np.asarray(position) + rotation @ np.asarray(offset)
    return {
        "camera_cm": (100*(OPTI_TO_UE @ camera_world)).tolist(),
        "forward": (OPTI_TO_UE @ optical_world[:, 2]).tolist(),
        "up": (OPTI_TO_UE @ -optical_world[:, 1]).tolist(),
    }


class Reader:
    def __init__(self, data):
        self.data, self.offset = data, 0

    def take(self, fmt):
        size = struct.calcsize('<'+fmt)
        if self.offset + size > len(self.data):
            raise ValueError("Truncated NatNet frame")
        out = struct.unpack_from('<'+fmt, self.data, self.offset)
        self.offset += size
        return out

    def count(self):
        n, = self.take('i')
        if n < 0 or n > 10000:
            raise ValueError("Invalid NatNet count")
        return n

    def skip(self, length):
        if length < 0 or self.offset + length > len(self.data):
            raise ValueError("Truncated NatNet array")
        self.offset += length

    def string(self):
        end = self.data.index(b'\0', self.offset)
        self.offset = end+1


def parse_natnet(data):
    """NatNet 3.x / 4.0 FrameOfData layout used by the verified Motive stream.

    Labeled-marker bit 0 means OCCLUDED (unlike rigid-body bit 0, which
    means tracking valid). Bit 1 means reconstructed from camera points;
    bit 4 identifies free/unlabeled points whose IDs may change on reacquisition.
    """
    r = Reader(data)
    message, length = r.take('HH')
    if message != 7:
        return None
    if length != len(data)-4:
        raise ValueError("NatNet payload length mismatch")
    frame, = r.take('I')
    for _ in range(r.count()):
        r.string()
        r.skip(12*r.count())
    r.skip(12*r.count())

    def rigid_body():
        body_id, = r.take('i')
        position = r.take('3f')
        quaternion = r.take('4f')
        error, flags = r.take('fH')
        valid = bool(flags & 1) and np.isfinite(position+quaternion).all()
        return body_id, {"position": position, "quaternion": quaternion, "valid": valid, "error": error}

    bodies = dict(rigid_body() for _ in range(r.count()))
    for _ in range(r.count()):
        r.take('i')
        for _ in range(r.count()):
            rigid_body()
    markers = {}
    for _ in range(r.count()):
        marker_id, = r.take('I')
        position = r.take('3f')
        size, flags, residual = r.take('fHf')
        visible = not(flags & 1) and bool(flags & 2) and np.isfinite(position).all()
        markers[marker_id] = {"position": position, "visible": visible,
                              "free": bool(flags & 16), "flags": flags, "residual": residual}
    exposure = transmitted = None
    if r.offset < len(data):
        # NatNet 3.1 force-plate/device analog channels, then timing trailer.
        for _kind in range(2):
            for _ in range(r.count()):
                r.take('i')
                for _ in range(r.count()):
                    r.skip(4*r.count())
        r.take('IId') # timecode, subframe, legacy timestamp
        exposure, _data_received, transmitted = r.take('QQQ')
        r.take('Hi') # frame flags and end-of-data sentinel
    return {"frame": frame, "bodies": bodies, "markers": markers,
            "exposure_ticks": exposure, "transmit_ticks": transmitted}


class OptiTrack:
    def __init__(self, config):
        self.config = config
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.frames = deque(maxlen=6000)
        self.clock = None
        self.frequency = None
        self.errors = 0
        self.server_version = None
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.socket.bind(('', config['data_port']))
        membership = socket.inet_aton(config['group']) + socket.inet_aton(config['interface'])
        self.socket.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, membership)
        self.socket.settimeout(.1)
        self.thread = threading.Thread(target=self._receive, daemon=True)
        self.thread.start()

    def check_server_version(self):
        # Read-only server description request on the command port.
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as command:
            command.bind((self.config['interface'], 0))
            command.settimeout(1.)
            command.sendto(struct.pack('<HH', 0, 0), (self.config['server'], self.config['command_port']))
            try:
                data, _ = command.recvfrom(65535)
            except socket.timeout:
                raise RuntimeError('NatNet server clock description timed out; cannot synchronize automatically.')
        if len(data) >= 268 and struct.unpack_from('<H', data)[0] == 1:
            self.server_version = tuple(data[264:268])
            print('NatNet server protocol:', self.server_version, flush=True)
            if self.server_version[:2] >= (4, 1) or self.server_version[0] < 3:
                raise RuntimeError('This receiver supports NatNet 3.x/4.0; this server requires a different packet layout.')
            if len(data) < 276:
                raise RuntimeError('NatNet server did not provide a clock frequency.')
            self.frequency = struct.unpack_from('<Q',data,268)[0]
            if self.frequency <= 0:
                raise RuntimeError('NatNet server clock frequency is invalid.')
            self.clock = NatNetClock(self.config,self.frequency,self.config.get('sync_max_uncertainty_s',.020))
        else:
            raise RuntimeError('Invalid NatNet server clock description.')

    def _receive(self):
        while not self.stop.is_set():
            try:
                data, sender = self.socket.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                return
            if sender[0] != self.config['server']:
                continue
            try:
                frame = parse_natnet(data)
                if frame is not None:
                    frame['received'] = time.monotonic()
                    frame['clock_generation'] = self.clock.mapping.generation if self.clock else 0
                    with self.lock:
                        self.frames.append(frame)
            except (ValueError, struct.error, OverflowError):
                self.errors += 1

    def latest(self):
        with self.lock:
            return self.frames[-1] if self.frames else None

    def pose_at(self, target, max_age):
        with self.lock:
            frames = list(self.frames)
        if not frames or self.clock is None:
            return None
        converted = self.clock.mapping.remote_time(target)
        if converted is None:
            return None
        target,_uncertainty = converted
        frames = [f for f in frames if f.get('exposure_ticks')
                  and f.get('clock_generation',0) == self.clock.mapping.generation]
        if len(frames) < 2:
            return None
        times = [f['exposure_ticks']/self.frequency for f in frames]
        index = int(np.searchsorted(times,target))
        # Never extrapolate. Wait for tracking to bracket the camera event.
        if index == 0 or index >= len(frames):
            return None
        left,right = index-1,index
        if times[right]-times[left] > min(max_age,.1):
            return None
        index = left if target-times[left] <= times[right]-target else right
        selected = frames[index]
        body = selected['bodies'].get(self.config['body_id'])
        if abs(times[index]-target) > max_age or not body or not body['valid']:
            return None
        a, b = frames[left], frames[right]
        ba, bb = a['bodies'].get(self.config['body_id']), b['bodies'].get(self.config['body_id'])
        if ba and bb and ba['valid'] and bb['valid'] and times[left] <= target <= times[right]:
            weight = (target-times[left])/(times[right]-times[left])
            position = np.asarray(ba['position'])*(1-weight)+np.asarray(bb['position'])*weight
            quaternion = interpolate_quaternion(ba['quaternion'], bb['quaternion'], weight)
            return position, quaternion
        return None

    def close(self):
        self.stop.set()
        if self.clock: self.clock.close()
        self.thread.join(timeout=.5)
        self.socket.close()


class AnchoredRows:
    def __init__(self, config):
        self.config = config
        self.rows = None

    def reset(self):
        self.rows = None

    def latch(self, frame):
        if self.rows is not None:
            return True
        visible = {i:m for i,m in frame['markers'].items() if m['visible']}
        groups = [row['marker_ids'] for row in self.config['rows']]
        if not all(all(i in visible for i in group) for group in groups):
            # Free-point IDs are ephemeral. Recover the stated 3+2 arrangement
            # only when there are exactly five reconstructed free points.
            free = sorted((i for i,m in visible.items() if m['free']),
                          key=lambda i: visible[i]['position'][0])
            if not self.config.get('auto_anchor_five_free_markers', False) or len(free) != 5:
                return False
            gaps = np.diff([visible[i]['position'][0] for i in free])
            split = int(np.argmax(gaps))+1
            if split not in (2,3) or gaps[split-1] < .3:
                return False
            groups = [free[split:], free[:split]] # row 1 at larger OptiTrack X
            if any(np.ptp([visible[i]['position'][0] for i in group]) > .15 for group in groups):
                return False
        rows = []
        for group in groups:
            points = np.array([visible[i]['position'] for i in group])
            y = self.config.get('ground_y_m')
            rows.append({'marker_ids': group, 'x': float(points[:,0].mean()),
                         'y': float(points[:,1].mean()) if y is None else float(y),
                         'z_min': float(points[:,2].min()), 'z_max': float(points[:,2].max())})
        self.rows = rows
        print('Latched stationary crop anchors:', json.dumps(rows), flush=True)
        return True

    def plants_cm(self):
        result = []
        for row in self.rows or []:
            for z in np.arange(row['z_min'], row['z_max']+1e-6, self.config['plant_spacing_m']):
                result.append((100*(OPTI_TO_UE @ [row['x'], row['y'], z])).tolist())
        if len(result) > 128:
            raise ValueError('Scene exceeds 128 plants; increase spacing.')
        return result
