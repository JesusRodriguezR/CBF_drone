"""Composite Unreal RGBA captures over matching Crazyflie camera frames.

Unreal renders all virtual geometry. This process receives camera and tracking
data, prepares scene requests, and blends Unreal's returned transparent image.
"""
import argparse
import csv
from collections import OrderedDict
import importlib
import json
import math
from pathlib import Path
import secrets
import signal
import socket
import struct
import sys
import threading
import time

import cv2
import numpy as np

from optitrack_scene import OptiTrack, AnchoredRows, camera_in_unreal
from clock_sync import GapClock
from cpx_tcp import ReliableCPXTCP
from experiment_recording import ExperimentRecorder

ROOT = Path(__file__).resolve().parents[3]
HEADER = struct.Struct('<4sIIIQ')
WINDOW = 'Unreal + Crazyflie mixed reality'


class CameraFeed:
    def __init__(self, config):
        package = Path(config['streamer_package']).expanduser()
        if not package.is_dir():
            raise RuntimeError('NanoCockpit source package not found: '+str(package))
        sys.path.insert(0, str(package))
        client_type = importlib.import_module('aideck_cpx_streamer.cpx').StreamerClient
        previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
        # Timestamp queries use the reliable CPX return path. Tiny clock packets
        # are independent of image traffic and cannot command flight controls.
        self.client = client_type(host=config['host'], port=config['port'], udp_send=False,
                                  log_fn=self._log)
        self.client.cpx.transport = ReliableCPXTCP(config['host'],config['port'])
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        self.latest = None
        self.clock = GapClock(self.client.cpx,config.get('sync_max_uncertainty_s',.020))
        self.error = None
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._receive, daemon=True)
        self.thread.start()

    @staticmethod
    def _log(*args, **kwargs):
        if args and str(args[0]).startswith('Function 0x0e, not a streamer packet'):
            return
        print(*args, **kwargs)

    def _receive(self):
        try:
            seq = 0
            for packet in self.client.receive():
                if self.stopped.is_set():
                    break
                if packet is None:
                    continue
                image, _, metadata = packet
                received = time.monotonic()
                stamp = int(metadata.frame_timestamp)
                if image.dtype != np.uint8 or image.ndim != 2:
                    raise ValueError('Expected NanoCockpit 8-bit grayscale frames')
                seq += 1
                self.latest = (seq, received, image.copy(), stamp)
        except Exception as error:
            self.error = str(error)

    def close(self):
        self.stopped.set()
        self.clock.close()
        self.client.shutdown()
        self.thread.join(timeout=.5)


class Lens:
    def __init__(self, config, width, height):
        path = config.get('calibration')
        if path:
            fs = cv2.FileStorage(str(Path(path).expanduser()), cv2.FILE_STORAGE_READ)
            if not fs.isOpened():
                raise ValueError('Cannot read calibration: '+path)
            self.K = fs.getNode('camera_matrix').mat()
            self.distortion = fs.getNode('distortion_coefficients').mat()
            cw, ch = fs.getNode('image_width').real(), fs.getNode('image_height').real()
            fs.release()
            if self.K is None or self.distortion is None:
                raise ValueError('Calibration must include camera_matrix and distortion_coefficients')
            if cw != width or ch != height:
                raise ValueError('Calibration dimensions must match the actual camera stream (%dx%d)' % (width,height))
            self.name = 'calibrated lens'
        else:
            fx = width/(2*math.tan(math.radians(config['nominal_horizontal_fov_deg']/2)))
            fy = height/(2*math.tan(math.radians(config['nominal_vertical_fov_deg']/2)))
            self.K = np.array([[fx,0,width/2], [0,fy,height/2], [0,0,1]], np.float64)
            self.distortion = np.zeros(5)
            self.name = 'nominal 87 deg lens (uncalibrated)'
        self.maps = None
        if np.any(self.distortion):
            self.maps = cv2.initUndistortRectifyMap(self.K, self.distortion, None, self.K,
                                                  (width,height), cv2.CV_32FC1)

    def prepare(self, gray):
        if self.maps is not None:
            gray = cv2.remap(gray, *self.maps, interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def load_render(path, session):
    # Unreal publishes via atomic rename: never consume a partially written image.
    try:
        data = Path(path).read_bytes()
    except FileNotFoundError:
        return None
    if len(data) < HEADER.size:
        return None
    magic, width, height, sid, seq = HEADER.unpack_from(data)
    if magic != b'UEAR' or sid != session or len(data) != HEADER.size+width*height*4:
        return None
    return seq, np.frombuffer(data, np.uint8, offset=HEADER.size).reshape(height,width,4)


def compose(background, rgba):
    if rgba.shape[:2] != background.shape[:2]:
        raise ValueError('Unreal render dimensions differ from the paired camera image')
    alpha = rgba[:,:,3:4].astype(np.float32)/255.
    return np.clip(rgba[:,:,:3][:,:,::-1]*alpha + background*(1-alpha),0,255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(ROOT/'unreal_scene.json'))
    parser.add_argument('--record-dir', help='new experiment directory; never overwrite an existing run')
    parser.add_argument('--condition', default='nominal', help='experimental condition label')
    parser.add_argument('--plant-height', type=float)
    parser.add_argument('--plant-spacing', type=float)
    parser.add_argument('--interface')
    parser.add_argument('--host')
    parser.add_argument('--calibration')
    parser.add_argument('--timing-log', default=str(ROOT/'PimientoAR'/'Saved'/'MixedReality'/'timing.csv'))
    parser.add_argument('--demo', action='store_true', help='explicit synthetic camera/scene for testing the Unreal bridge')
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--seconds', type=float, default=0.)
    parser.add_argument('--snapshot', help='write the latest paired composite image')
    parser.add_argument('--report', help='write JSON test/run statistics')
    parser.add_argument('--require-render', action='store_true', help='exit unsuccessfully unless Unreal returned nonempty plant imagery')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    recorder = None
    for value, section, key in (
        (args.plant_height,'scene','plant_height_m'), (args.plant_spacing,'scene','plant_spacing_m'),
        (args.interface,'optitrack','interface'), (args.host,'camera','host'),
        (args.calibration,'camera','calibration')):
        if value is not None:
            config[section][key] = value
    if not 0 < config['scene']['plant_height_m'] <= 10 or config['scene']['plant_spacing_m'] <= 0:
        parser.error('height must be in (0,10] m and spacing must be positive')
    if config['unreal']['request_fps'] <= 0:
        parser.error('request_fps must be positive')
    sync = config.get('clock_sync',{})
    sync_limit = sync.get('max_uncertainty_ms',20.)/1000.
    config['camera']['sync_max_uncertainty_s'] = sync_limit
    config['optitrack']['sync_max_uncertainty_s'] = sync_limit
    session = secrets.randbits(32)
    send = socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
    camera = tracking = None
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    rows = AnchoredRows(config['scene'])
    pending = OrderedDict()
    last_camera = last_render = 0
    last_counted_camera = 0
    lens = None
    last_size = None
    last_request = last_completed = 0.
    started = time.monotonic()
    status = 'Starting receivers'
    display = np.zeros((320,640,3), np.uint8)
    last_composite = None
    stats = {'renderer':'Unreal Engine', 'synthetic':args.demo, 'camera_frames':0, 'requests':0,
             'composites':0, 'nontransparent_pixels':0, 'render_latency_ms':[], 'status':status}
    timing_path = Path(args.timing_log)
    timing_path.parent.mkdir(parents=True, exist_ok=True)
    timing_file = timing_path.open('w', newline='')
    timing = csv.writer(timing_file)
    timing.writerow(['frame_id','camera_device_us','received_host_s','mapped_eof_host_s',
                     'gap_clock_uncertainty_ms','natnet_clock_uncertainty_ms','pose_target_host_s','pose_available',
                     'body_x_m','body_y_m','body_z_m','qx','qy','qz','qw'])
    try:
        if args.record_dir:
            recorder = ExperimentRecorder(args.record_dir,config,args.condition)
        if args.demo:
            rows.rows = [{'x':x,'y':0.,'z_min':0.,'z_max':1.2} for x in (-.65,.65)]
        else:
            tracking = OptiTrack(config['optitrack'])
            tracking.check_server_version()
            camera = CameraFeed(config['camera'])
        if not args.headless:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(WINDOW, 800, 800)
        print('Unreal compositor ready. Automatic GAP8 + NatNet clock sync. Q quit; A re-anchor; +/- height.', flush=True)
        while not stop.is_set():
            now = time.monotonic()
            if args.seconds and now-started >= args.seconds:
                break
            if camera and camera.error:
                raise RuntimeError(camera.error)
            if args.demo:
                seq = int((now-started)*15)+1
                yy,xx = np.indices((320,320))
                image = (80+30*((xx//40+yy//40)%2)).astype(np.uint8)
                packet = (seq,now,image)
                # Translate sideways to exercise parallax while facing OptiTrack +Z.
                pose = ([.15*math.sin(now-started),.55,-2.], [0.,0.,0.,1.])
            else:
                packet = camera.latest
                pose = None
            if packet is None:
                status = 'Waiting for AI-deck camera frames'
            elif packet[0] != last_camera and now-last_request >= 1/config['unreal']['request_fps']:
                seq, received, image = packet[:3]
                source_us = packet[3] if len(packet)>3 else 0
                mapped = camera.clock.frame_time(source_us,now) if camera else (received,0.)
                mapped_time = mapped[0] if mapped else None
                last_request = now
                if seq != last_counted_camera:
                    stats['camera_frames'] += 1
                    last_counted_camera = seq
                height,width = image.shape
                if last_size != (width,height):
                    lens = Lens(config['camera'],width,height)
                    last_size = (width,height)
                    pending.clear()
                    print('Camera %dx%d; %s' % (width,height,lens.name),flush=True)
                background = lens.prepare(image)
                fresh = now-received <= config.get('camera_max_age_s', 5.)
                if tracking:
                    frame = tracking.latest()
                    if frame and now-frame['received'] <= config['tracking_max_age_s']:
                        if rows.latch(frame):
                            saved = ROOT/'PimientoAR'/'Saved'/'MixedReality'/'anchors.json'
                            if not saved.exists() or not getattr(rows,'saved',False):
                                saved.parent.mkdir(parents=True,exist_ok=True)
                                saved.write_text(json.dumps(rows.rows,indent=2))
                                rows.saved = True
                    target = mapped_time
                    natnet_sync = tracking.clock.mapping.status(now) if tracking.clock else {'locked':False,'uncertainty_ms':None}
                    combined = mapped[1]*1000+natnet_sync['uncertainty_ms'] if mapped and natnet_sync['locked'] else float('inf')
                    pose = tracking.pose_at(target,config['tracking_max_age_s']) if fresh and target is not None and combined <= sync.get('max_combined_uncertainty_ms',30.) else None
                    timing.writerow([seq,source_us,received,mapped_time,mapped[1]*1000. if mapped else None,
                                     natnet_sync['uncertainty_ms'],target,pose is not None,
                                     *(list(pose[0])+list(pose[1]) if pose is not None else ['']*7)])
                    timing_file.flush()
                if not fresh:
                    status = 'Camera feed is stale'
                    last_camera = seq
                elif mapped is None:
                    status = 'Waiting for GAP8 clock sync (requires updated firmware)'
                elif tracking and not natnet_sync['locked']:
                    status = 'Waiting for NatNet clock sync'
                elif pose is None:
                    status = 'Waiting for bounded clock sync and bracketed CFbl pose'
                elif rows.rows is None:
                    status = 'Waiting for the five crop anchor markers'
                else:
                    request = camera_in_unreal(*pose,config['camera']['offset_body_m'])
                    request.update({'width':width,'height':height,'session':session,'frame_id':seq,
                                    'source_time_s':mapped_time,
                                    'fx':float(lens.K[0,0]),'fy':float(lens.K[1,1]),
                                    'cx':float(lens.K[0,2]),'cy':float(lens.K[1,2]),
                                    'plants_cm':rows.plants_cm(),
                                    'plant_height_m':config['scene']['plant_height_m']})
                    send.sendto(json.dumps(request,allow_nan=False,separators=(',',':')).encode(),
                                ('127.0.0.1',config['unreal']['port']))
                    pending[seq] = (background,now,request,received)
                    while len(pending) > 32:
                        pending.popitem(last=False)
                    last_request = now
                    stats['requests'] += 1
                    last_camera = seq
                    status = 'Waiting for Unreal render' if now-last_completed > config['render_timeout_s'] else 'Live Unreal render'
                if pose is None or rows.rows is None or not fresh:
                    pending.clear()
                    display = background
                elif last_composite is None:
                    display = background
            result = load_render(config['unreal']['output'],session)
            if result and result[0] != last_render:
                seq,rgba = result
                last_render = seq
                paired = pending.pop(seq,None)
                if paired and now-paired[1] <= config['render_timeout_s']:
                    if recorder:
                        recorder.record(seq,paired[0],rgba,paired[2],paired[3],paired[1],now)
                    last_composite = compose(paired[0],rgba)
                    display = last_composite.copy()
                    last_completed = now
                    stats['composites'] += 1
                    stats['nontransparent_pixels'] = int(np.count_nonzero(rgba[:,:,3]))
                    stats['render_latency_ms'].append(1000*(now-paired[1]))
                    status = 'Live Unreal render'
                    for old in list(pending):
                        if old < seq:
                            del pending[old]
            # Hide old imagery when either input stops, even if no new camera packet arrives.
            # Keep the most recent complete image/render pair between camera
            # arrivals. A slow camera is separate from stale tracking; never
            # reproject an old background using the drone's newer pose.
            if camera and camera.latest and now-camera.latest[1] > config.get('camera_max_age_s', 5.):
                status = 'Camera feed is stale'
                display = lens.prepare(camera.latest[2]) if lens else display
                pending.clear()
            if tracking:
                clocks_locked = camera.clock.mapping.status(now)['locked'] and tracking.clock.mapping.status(now)['locked']
                newest = tracking.latest()
                body = newest['bodies'].get(config['optitrack']['body_id']) if newest else None
                if not newest or now-newest['received'] > config['tracking_max_age_s'] or not body or not body['valid']:
                    status = 'Waiting for valid, fresh CFbl tracking'
                    pending.clear()
                    if camera.latest and lens:
                        display = lens.prepare(camera.latest[2])
                elif not clocks_locked:
                    status = 'Waiting for automatic GAP8 / NatNet clock sync'
                    pending.clear()
                    if camera.latest and lens:
                        display = lens.prepare(camera.latest[2])
            stats['status'] = status
            if not args.headless:
                shown = display.copy()
                label = ('SYNTHETIC TEST | ' if args.demo else '')+status
                cv2.putText(shown,label,(6,16),cv2.FONT_HERSHEY_SIMPLEX,.35,(0,230,255),1,cv2.LINE_AA)
                cv2.putText(shown,'Height %.2f m | +/- | A anchors' % config['scene']['plant_height_m'],
                            (6,shown.shape[0]-8),cv2.FONT_HERSHEY_SIMPLEX,.35,(255,255,255),1,cv2.LINE_AA)
                cv2.imshow(WINDOW,shown)
                key = cv2.waitKey(5) & 255
                # Some Linux HighGUI backends return -1 for this window property
                # even while the window is open. Use explicit keys to exit.
                if key in (ord('q'),27):
                    break
                if key in (ord('+'),ord('=')):
                    config['scene']['plant_height_m'] = min(10.,config['scene']['plant_height_m']*1.1)
                elif key == ord('-'):
                    config['scene']['plant_height_m'] = max(.05,config['scene']['plant_height_m']/1.1)
                elif key == ord('a') and not args.demo:
                    rows.reset(); rows.saved = False; pending.clear()
            else:
                time.sleep(.005)
    finally:
        if recorder: recorder.close()
        if camera: camera.close()
        if tracking: tracking.close()
        send.close()
        timing_file.close()
        if not args.headless: cv2.destroyAllWindows()
        if args.snapshot and last_composite is not None:
            cv2.imwrite(args.snapshot,last_composite)
        stats['plant_height_m'] = config['scene']['plant_height_m']
        stats['gap_clock'] = camera.clock.mapping.status() if camera else None
        stats['natnet_clock'] = tracking.clock.mapping.status() if tracking and tracking.clock else None
        stats['rows'] = rows.rows
        stats['elapsed_s'] = time.monotonic()-started
        samples = stats.pop('render_latency_ms')
        stats['median_render_latency_ms'] = float(np.median(samples)) if samples else None
        if args.report: Path(args.report).write_text(json.dumps(stats,indent=2))
        print(json.dumps(stats,indent=2),flush=True)
    if args.require_render and not(stats['composites'] and stats['nontransparent_pixels']):
        raise SystemExit('No nonempty Unreal render was composited.')


if __name__ == '__main__':
    main()
