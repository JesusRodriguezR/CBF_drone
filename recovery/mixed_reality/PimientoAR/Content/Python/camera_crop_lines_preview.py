"""Project repeated pimiento plants along OptiTrack-anchored rows into the AI-deck view."""

import argparse
import importlib
import itertools
import json
import math
import os
import subprocess
import socket
import struct
import sys
import threading

import cv2
import numpy as np
from vtk_plant_renderer import PlantRenderer

STREAMER_PACKAGE = "~/Documents/Crazyflie/aideck-gap8-examples/nanocockpit/client/aideck_cpx_streamer"
GROUP = "239.255.42.99"
INTERFACE = "169.254.67.122"
BODY_ID = 26
ROWS = {"row 1": (50641, 50644, 50750), "row 2": (50713, 50749)}
WINDOW = "OptiTrack crop-row projection"


def parse_frame(data):
    """Read rigid bodies and labeled markers from a NatNet FrameOfData packet."""
    if len(data) < 8 or struct.unpack_from("<H", data)[0] != 7:
        return None
    offset = 4
    frame = struct.unpack_from("<I", data, offset)[0]; offset += 4
    marker_set_count = struct.unpack_from("<I", data, offset)[0]; offset += 4
    for _ in range(marker_set_count):
        end = data.index(b"\0", offset); offset = end + 1
        count = struct.unpack_from("<I", data, offset)[0]; offset += 4 + 12 * count
    other_count = struct.unpack_from("<I", data, offset)[0]; offset += 4 + 12 * other_count
    rigid_count = struct.unpack_from("<I", data, offset)[0]; offset += 4
    rigid_bodies = {}
    for _ in range(rigid_count):
        body_id = struct.unpack_from("<i", data, offset)[0]
        position = struct.unpack_from("<3f", data, offset + 4)
        quat = struct.unpack_from("<4f", data, offset + 16)
        valid = bool(struct.unpack_from("<H", data, offset + 36)[0] & 1)
        offset += 38
        rigid_bodies[body_id] = (position, quat, valid)
    skeleton_count = struct.unpack_from("<I", data, offset)[0]; offset += 4
    for _ in range(skeleton_count):
        offset += 4
        bone_count = struct.unpack_from("<I", data, offset)[0]; offset += 4 + 38 * bone_count
    labeled_count = struct.unpack_from("<I", data, offset)[0]; offset += 4
    labeled = {}
    for _ in range(labeled_count):
        marker_id = struct.unpack_from("<I", data, offset)[0]
        position = struct.unpack_from("<3f", data, offset + 4)
        offset += 26
        labeled[marker_id] = np.asarray(position, dtype=np.float64)
    return frame, rigid_bodies, labeled


def rotation_from_quaternion(q):
    x, y, z, w = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


class NatNetFeed:
    def __init__(self, interface):
        self.interface = interface
        self.latest = None
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.socket.bind(("", 1511))
        request = struct.pack("=4s4s", socket.inet_aton(GROUP), socket.inet_aton(interface))
        self.socket.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, request)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while True:
            data, _ = self.socket.recvfrom(65535)
            parsed = parse_frame(data)
            if parsed is not None:
                self.latest = parsed

    def close(self):
        self.socket.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="aideck.local")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--streamer-package", default=STREAMER_PACKAGE)
    parser.add_argument("--interface", default=INTERFACE, help="wired OptiTrack interface IPv4 address")
    parser.add_argument("--row1-markers", default="50641,50644,50750")
    parser.add_argument("--row2-markers", default="50713,50749")
    parser.add_argument("--plant-spacing", type=float, default=0.6, help="distance between projected plant bases along each row (m)")
    parser.add_argument("--plant-height", type=float, help="plant height in meters; +/- adjusts it live")
    parser.add_argument("--calibration", help="camera calibration YAML; otherwise use published 87 degree FOV")
    args = parser.parse_args()
    if args.plant_spacing <= 0 or (args.plant_height is not None and args.plant_height <= 0):
        parser.error("plant spacing and height must be positive")

    package = os.path.expanduser(args.streamer_package)
    sys.path.insert(0, package)
    streamer = importlib.import_module("aideck_cpx_streamer.cpx").StreamerClient(
        host=args.host, port=args.port, udp_send=True)
    natnet = NatNetFeed(args.interface)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    ids = {
        "row 1": tuple(int(v) for v in args.row1_markers.split(",")),
        "row 2": tuple(int(v) for v in args.row2_markers.split(",")),
    }
    frames = iter(streamer.receive())
    try:
        first = next(frames)
        for image, _tof, metadata in itertools.chain((first,), frames):
            gray = np.asarray(image)
            if gray.dtype != np.uint8:
                gray = cv2.convertScaleAbs(gray, alpha=255.0 / max(float(gray.max()), 1.0))
            view = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            h, w = gray.shape
            if args.calibration:
                fs = cv2.FileStorage(args.calibration, cv2.FILE_STORAGE_READ)
                K = fs.getNode("camera_matrix").mat(); distortion = fs.getNode("distortion_coefficients").mat(); fs.release()
            else:
                focal = (w / 2.0) / math.tan(math.radians(87.0 / 2.0))
                K = np.array([[focal, 0, w/2], [0, focal, h/2], [0, 0, 1]], dtype=np.float64)
                distortion = np.zeros((5, 1))
            if distortion is not None and np.any(distortion):
                view = cv2.undistort(view, K, distortion)
            if "renderer" not in locals():
                project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
                repo_dir = os.path.abspath(os.path.join(project_dir, "../../.."))
                saved_dir = os.path.join(project_dir, "Saved", "AR")
                os.makedirs(saved_dir, exist_ok=True)
                mesh_json = os.path.join(saved_dir, "plant_mesh.json")
                if not os.path.isfile(mesh_json):
                    exporter = os.path.join(saved_dir, "export_mesh")
                    subprocess.run(["g++", "-std=c++17", "-O2", os.path.join(os.path.dirname(__file__), "export_mesh.cpp"), "-lassimp", "-o", exporter], check=True)
                    with open(mesh_json, "w") as output:
                        subprocess.run([exporter, os.path.join(repo_dir, "high_poly_pimiento_plant.fbx")], stdout=output, check=True)
                with open(mesh_json, "r") as source:
                    mesh_data = json.load(source)
                renderer = PlantRenderer(mesh_data, w, h)
                if args.plant_height is None:
                    args.plant_height = renderer.native_height
                print("Plant height: %.3f m; use +/- to adjust" % args.plant_height, flush=True)
            streamer.send_reply(metadata, None)
            state = natnet.latest
            if state:
                frame_no, bodies, points = state
                body = bodies.get(BODY_ID)
                if body:
                    p_body, q, body_valid = body
                    R_wb = rotation_from_quaternion(q)
                    R_bc = np.diag([-1.0, -1.0, 1.0])
                    R_wc = R_wb @ R_bc
                    camera_world = np.asarray(p_body) + R_wb @ np.array([0.0, -0.003, 0.025])
                    plant_bases = []
                    for row_index, (name, marker_ids) in enumerate(ids.items()):
                        row_points = [points[i] for i in marker_ids if i in points]
                        if len(row_points) < 2:
                            cv2.putText(view, name + ": waiting for >=2 labeled anchors", (8, 18 + 20*row_index), cv2.FONT_HERSHEY_SIMPLEX, .38, (0, 190, 255), 1)
                            continue
                        row_points = np.asarray(row_points)
                        anchor_x, anchor_y = np.mean(row_points[:, :2], axis=0)
                        z0, z1 = row_points[:, 2].min(), row_points[:, 2].max()
                        plant_bases.extend([anchor_x, anchor_y, float(z)] for z in np.arange(z0, z1 + args.plant_spacing * 0.25, args.plant_spacing))
                    status = "valid" if body_valid else "invalid"
                    cv2.putText(view, "NatNet frame %d | CFbl %s" % (frame_no, status), (8, h-8), cv2.FONT_HERSHEY_SIMPLEX, .35, (255,255,255), 1)
                    if body_valid and plant_bases:
                        rgb = renderer.render_world(camera_world, R_wc, K, plant_bases, args.plant_height)
                        rendered = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).astype(np.int16)
                        b, g, r = cv2.split(rendered)
                        key_distance = np.maximum.reduce((255-r, g, 255-b))
                        alpha = np.clip((key_distance - 3) / 34.0, 0.0, 1.0)[:, :, None]
                        view[:] = (rendered * alpha + view.astype(np.int16) * (1.0-alpha)).clip(0,255).astype(np.uint8)
            cv2.putText(view, "Height %.2fm | +/- adjust" % args.plant_height, (8, 14), cv2.FONT_HERSHEY_SIMPLEX, .35, (255,255,255), 1)
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xff
            if key in (ord("+"), ord("=")):
                args.plant_height *= 1.1
            elif key == ord("-"):
                args.plant_height = max(0.05, args.plant_height / 1.1)
            elif key in (27, ord("q")):
                break
    finally:
        streamer.shutdown(); natnet.close(); cv2.destroyAllWindows()
        if "renderer" in locals():
            renderer.close()


if __name__ == "__main__":
    main()
