"""Render the pimiento FBX in 3D over a live camera view.

Put the printed marker flat where the plant base should sit and face it toward
the AI-deck camera. The 3D plant rises along the marker's surface normal. Press Q or
Escape to quit. Camera intrinsics are approximate unless a calibration YAML is
supplied.
"""

import argparse
import importlib
import itertools
import json
import math
import os
import subprocess
import socket
import sys
import time

import cv2
import numpy as np
from vtk_plant_renderer import PlantRenderer

PREVIEW_WINDOW = "Pimiento AR — live 3D plant overlay"


def load_intrinsics(path, width, height):
    if path:
        fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
        camera_matrix = fs.getNode("camera_matrix").mat()
        distortion = fs.getNode("distortion_coefficients").mat()
        fs.release()
        if camera_matrix is None or distortion is None:
            raise RuntimeError("Calibration file needs camera_matrix and distortion_coefficients")
        return camera_matrix, distortion

    # Bitcraze's AI-deck monochrome camera module datasheet specifies 87°
    # horizontal and vertical FOV. This gives a useful initial pinhole model;
    # calibrate the assembled camera to account for lens distortion and crops.
    fov_x = math.radians(87.0)
    fov_y = math.radians(87.0)
    focal_x = (width / 2.0) / math.tan(fov_x / 2.0)
    focal_y = (height / 2.0) / math.tan(fov_y / 2.0)
    return np.array([[focal_x, 0, width / 2], [0, focal_y, height / 2], [0, 0, 1]], dtype=np.float64), np.zeros((5, 1))


class FloorPoseFilter:
    """Stabilize marker +Z while allowing responsive yaw around that axis."""

    def __init__(self, normal_tau, yaw_tau, position_tau):
        self.normal_tau = max(float(normal_tau), 1e-4)
        self.yaw_tau = max(float(yaw_tau), 1e-4)
        self.position_tau = max(float(position_tau), 1e-4)
        self.normal = None
        self.x_axis = None
        self.position = None
        self.last_time = None

    def initial_guess(self):
        if self.normal is None:
            return None, None
        rotation = np.column_stack((self.x_axis, np.cross(self.normal, self.x_axis), self.normal))
        rvec, _ = cv2.Rodrigues(rotation.astype(np.float64))
        return rvec, self.position.reshape(3, 1).astype(np.float64)

    def update(self, rvec, tvec, timestamp):
        measured_rotation, _ = cv2.Rodrigues(rvec)
        measured_x = measured_rotation[:, 0]
        measured_normal = measured_rotation[:, 2]
        measured_position = np.asarray(tvec, dtype=np.float64).reshape(3)
        if self.normal is None or self.last_time is None or timestamp - self.last_time > 0.75:
            self.normal = measured_normal / np.linalg.norm(measured_normal)
            self.x_axis = measured_x / np.linalg.norm(measured_x)
            self.position = measured_position
        else:
            dt = max(1e-3, min(float(timestamp - self.last_time), 0.25))
            normal_alpha = 1.0 - math.exp(-dt / self.normal_tau)
            yaw_alpha = 1.0 - math.exp(-dt / self.yaw_tau)
            position_alpha = 1.0 - math.exp(-dt / self.position_tau)

            # Keep the normal on the same hemisphere if the planar PnP solver
            # briefly selects its alternate solution.
            if np.dot(measured_normal, self.normal) < 0.0:
                measured_normal = -measured_normal
                measured_x = -measured_x
            normal = (1.0 - normal_alpha) * self.normal + normal_alpha * measured_normal
            normal /= np.linalg.norm(normal)

            x_reference = self.x_axis - np.dot(self.x_axis, normal) * normal
            x_candidate = measured_x - np.dot(measured_x, normal) * normal
            x_reference /= max(np.linalg.norm(x_reference), 1e-8)
            x_candidate /= max(np.linalg.norm(x_candidate), 1e-8)
            if np.dot(x_candidate, x_reference) < 0.0:
                x_candidate = -x_candidate
            x_axis = (1.0 - yaw_alpha) * x_reference + yaw_alpha * x_candidate
            x_axis /= np.linalg.norm(x_axis)
            y_axis = np.cross(normal, x_axis)
            y_axis /= np.linalg.norm(y_axis)
            x_axis = np.cross(y_axis, normal)

            self.normal = normal
            self.x_axis = x_axis
            self.position = (1.0 - position_alpha) * self.position + position_alpha * measured_position
        self.last_time = timestamp
        filtered_rotation = np.column_stack((self.x_axis, np.cross(self.normal, self.x_axis), self.normal))
        filtered_rvec, _ = cv2.Rodrigues(filtered_rotation.astype(np.float64))
        return filtered_rvec, self.position.reshape(3, 1).astype(np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="aideck.local", help="AI-deck streamer host (default: aideck.local)")
    parser.add_argument("--port", type=int, default=5000, help="AI-deck streamer port (default: 5000)")
    parser.add_argument("--streamer-package", default="~/Documents/Crazyflie/aideck-gap8-examples/nanocockpit/client/aideck_cpx_streamer",
                        help="NanoCockpit Python package directory")
    parser.add_argument("--marker-size", type=float, default=0.10, help="printed marker width in meters (default: 100 mm)")
    parser.add_argument("--calibration", help="OpenCV YAML camera calibration file")
    parser.add_argument("--udp-port", type=int, default=5005, help="localhost pose feed port; 0 disables UDP")
    parser.add_argument("--plant-scale", type=float, default=1.0, help="scale the FBX model (default: source size)")
    parser.add_argument("--normal-smoothing", "--rotation-smoothing", dest="normal_smoothing",
                        type=float, default=0.30,
                        help="marker Z-axis smoothing time constant in seconds (default: 0.30)")
    parser.add_argument("--yaw-smoothing", type=float, default=0.08,
                        help="rotation about marker Z time constant in seconds (default: 0.08)")
    parser.add_argument("--position-smoothing", type=float, default=0.08,
                        help="position smoothing time constant in seconds (default: 0.08)")
    args = parser.parse_args()

    streamer_package = os.path.expanduser(args.streamer_package)
    if not os.path.isdir(streamer_package):
        raise SystemExit("NanoCockpit streamer package not found: %s (set --streamer-package)" % streamer_package)
    sys.path.insert(0, streamer_package)
    try:
        streamer_module = importlib.import_module("aideck_cpx_streamer.cpx")
    except ImportError as error:
        raise SystemExit("Could not import NanoCockpit StreamerClient: %s" % error) from error
    streamer = streamer_module.StreamerClient(host=args.host, port=args.port, udp_send=True)
    frames = iter(streamer.receive())
    try:
        first_frame, _tof, first_metadata = next(frames)
    except StopIteration as error:
        streamer.shutdown()
        raise SystemExit("AI-deck streamer ended before sending a camera frame") from error

    actual_width = int(first_metadata.frame_width)
    actual_height = int(first_metadata.frame_height)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters_create() if hasattr(cv2.aruco, "DetectorParameters_create") else cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(dictionary, params) if hasattr(cv2.aruco, "ArucoDetector") else None
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if args.udp_port else None
    camera_matrix, distortion = load_intrinsics(args.calibration, actual_width, actual_height)
    project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    repo_dir = os.path.abspath(os.path.join(project_dir, "../../.."))
    mesh_json = os.path.join(project_dir, "Saved", "AR", "plant_mesh.json")
    if not os.path.isfile(mesh_json):
        os.makedirs(os.path.dirname(mesh_json), exist_ok=True)
        exporter_source = os.path.join(os.path.dirname(__file__), "export_mesh.cpp")
        exporter = os.path.join(project_dir, "Saved", "AR", "export_mesh")
        fbx_path = os.path.join(repo_dir, "high_poly_pimiento_plant.fbx")
        subprocess.run(["g++", "-std=c++17", "-O2", exporter_source, "-lassimp", "-o", exporter], check=True)
        with open(mesh_json, "w") as mesh_file:
            subprocess.run([exporter, fbx_path], stdout=mesh_file, check=True)
    with open(mesh_json, "r") as mesh_file:
        mesh_data = json.load(mesh_file)
    plant_renderer = PlantRenderer(mesh_data, actual_width, actual_height, args.plant_scale)
    pose_filter = FloorPoseFilter(args.normal_smoothing, args.yaw_smoothing, args.position_smoothing)
    print("Loaded 3D FBX geometry:", len(mesh_data["faces"]), "triangles")
    marker_corners_3d = np.float32([
        [-args.marker_size / 2, args.marker_size / 2, 0],
        [args.marker_size / 2, args.marker_size / 2, 0],
        [args.marker_size / 2, -args.marker_size / 2, 0],
        [-args.marker_size / 2, -args.marker_size / 2, 0],
    ])
    calibration_note = "CALIBRATED CAMERA" if args.calibration else "AI-DECK 87° FOV MODEL — calibrate for accurate registration"
    print("Crazyflie camera preview started (%dx%d). Stop plt_viewer before starting this viewer. "
          "Marker id 0, %.0f mm. Plant rises along marker normal. Q/Esc quits. " %
          (actual_width, actual_height, args.marker_size * 1000.0) + calibration_note)
    cv2.namedWindow(PREVIEW_WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    initial_scale = min(960.0 / actual_width, 720.0 / actual_height)
    cv2.resizeWindow(PREVIEW_WINDOW, int(actual_width * initial_scale), int(actual_height * initial_scale))

    try:
        for gray_frame, _tof_frame, metadata in itertools.chain(((first_frame, _tof, first_metadata),), frames):
            gray = np.asarray(gray_frame)
            if gray.dtype != np.uint8:
                gray = cv2.convertScaleAbs(gray, alpha=255.0 / max(float(np.max(gray)), 1.0))
            frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            if frame.shape[1] != actual_width or frame.shape[0] != actual_height:
                raise RuntimeError("AI-deck camera resolution changed during the stream")
            streamer.send_reply(metadata, None)
            if distortion is not None and np.any(distortion):
                frame = cv2.undistort(frame, camera_matrix, distortion)
            pose_distortion = np.zeros_like(distortion) if distortion is not None else None
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if detector:
                corners, ids, _ = detector.detectMarkers(gray)
            else:
                corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary, parameters=params)

            cv2.putText(frame, calibration_note, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 190, 255), 2)
            if ids is not None:
                cv2.aruco.drawDetectedMarkers(frame, corners, ids)
                for corner, marker_id in zip(corners, ids.flatten()):
                    if marker_id != 0:
                        continue
                    image_points = corner.reshape(4, 2).astype(np.float32)
                    guess_rvec, guess_tvec = pose_filter.initial_guess()
                    if guess_rvec is None:
                        solved, rvec, tvec = cv2.solvePnP(
                            marker_corners_3d, image_points, camera_matrix, pose_distortion,
                            flags=cv2.SOLVEPNP_IPPE_SQUARE
                        )
                    else:
                        solved, rvec, tvec = cv2.solvePnP(
                            marker_corners_3d, image_points, camera_matrix, pose_distortion,
                            guess_rvec, guess_tvec, True, flags=cv2.SOLVEPNP_ITERATIVE
                        )
                    if not solved:
                        continue
                    rvec, tvec = pose_filter.update(rvec, tvec, time.perf_counter())
                    cv2.drawFrameAxes(frame, camera_matrix, pose_distortion, rvec, tvec, 0.08, 2)
                    distance = float(np.linalg.norm(tvec))
                    label = "marker 0  %.2f m" % distance
                    center = tuple(np.mean(image_points, axis=0).astype(int))
                    cv2.putText(frame, label, (center[0] - 70, center[1] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 255, 30), 2)
                    rendered_rgb = plant_renderer.render(rvec, tvec, camera_matrix)
                    rendered = cv2.cvtColor(rendered_rgb, cv2.COLOR_RGB2BGR)
                    b, g, r = cv2.split(rendered.astype(np.int16))
                    key_distance = np.maximum.reduce((255 - r, g, 255 - b))
                    alpha = np.clip((key_distance - 3) / 34.0, 0.0, 1.0).astype(np.float32)[:, :, None]
                    frame[:] = (rendered.astype(np.float32) * alpha +
                                frame.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)
                    if udp:
                        packet = {
                            "timestamp": time.time(), "marker_id": int(marker_id),
                            "marker_size_m": args.marker_size,
                            "rvec_camera_from_marker": rvec.reshape(-1).tolist(),
                            "tvec_camera_from_marker_m": tvec.reshape(-1).tolist(),
                            "camera_matrix": camera_matrix.tolist(),
                            "image_size": [frame.shape[1], frame.shape[0]],
                        }
                        udp.sendto(json.dumps(packet, separators=(",", ":")).encode("utf-8"), ("127.0.0.1", args.udp_port))
            cv2.imshow(PREVIEW_WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
    finally:
        streamer.shutdown()
        cv2.destroyAllWindows()
        plant_renderer.close()
        if udp:
            udp.close()


if __name__ == "__main__":
    main()
