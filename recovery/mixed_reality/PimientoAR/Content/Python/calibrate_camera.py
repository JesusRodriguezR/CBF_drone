"""Calibrate the Crazyflie AI-deck camera from a printed checkerboard.

Default board: 9x6 inner corners, 25 mm squares. Capture 15+ views at varied
tilts and distances. Press SPACE to capture a view, Q to finish early.
"""

import argparse
import importlib
import itertools
import os
import sys

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="aideck.local", help="AI-deck streamer host")
    parser.add_argument("--port", type=int, default=5000, help="AI-deck streamer port")
    parser.add_argument("--streamer-package", default="~/Documents/Crazyflie/aideck-gap8-examples/nanocockpit/client/aideck_cpx_streamer")
    parser.add_argument("--cols", type=int, default=9, help="checkerboard inner corners across")
    parser.add_argument("--rows", type=int, default=6, help="checkerboard inner corners down")
    parser.add_argument("--square-size", type=float, default=0.025, help="square edge in meters")
    parser.add_argument("--output", default="camera_calibration.yml")
    args = parser.parse_args()

    pattern = (args.cols, args.rows)
    obj_template = np.zeros((args.rows * args.cols, 3), np.float32)
    obj_template[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2)
    obj_template *= args.square_size
    object_points, image_points = [], []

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
    print("Show the entire checkerboard at varied tilt/distance. SPACE captures; Q calibrates. Stop plt_viewer first.")
    try:
        for source_frame, _tof, metadata in itertools.chain(((first_frame, _tof, first_metadata),), frames):
            gray = np.asarray(source_frame)
            if gray.dtype != np.uint8:
                gray = cv2.convertScaleAbs(gray, alpha=255.0 / max(float(np.max(gray)), 1.0))
            frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            streamer.send_reply(metadata, None)
            found, corners = cv2.findChessboardCorners(gray, pattern)
            if found:
                corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                    (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
                cv2.drawChessboardCorners(frame, pattern, corners, found)
            cv2.putText(frame, "Captured views: %d (SPACE add, Q finish)" % len(image_points),
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
            cv2.imshow("Camera calibration", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" ") and found:
                object_points.append(obj_template.copy())
                image_points.append(corners.copy())
                print("Captured view", len(image_points))
            elif key in (ord("q"), 27):
                break
    finally:
        streamer.shutdown()
        cv2.destroyAllWindows()

    if len(image_points) < 10:
        raise SystemExit("Need at least 10 usable checkerboard views; captured %d" % len(image_points))
    height, width = gray.shape
    rms, camera_matrix, distortion, _, _ = cv2.calibrateCamera(object_points, image_points, (width, height), None, None)
    fs = cv2.FileStorage(args.output, cv2.FILE_STORAGE_WRITE)
    fs.write("camera_matrix", camera_matrix)
    fs.write("distortion_coefficients", distortion)
    fs.write("image_width", width)
    fs.write("image_height", height)
    fs.release()
    print("Saved", os.path.abspath(args.output), "RMS reprojection error:", rms)


if __name__ == "__main__":
    main()
