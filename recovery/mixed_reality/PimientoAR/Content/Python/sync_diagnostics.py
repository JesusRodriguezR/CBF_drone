"""Measure automatic NatNet/GAP8 clock synchronization without starting Unreal."""
import argparse
import json
from pathlib import Path
import time

from optitrack_scene import OptiTrack
from unreal_compositor import CameraFeed, ROOT

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--config',default=str(ROOT/'unreal_scene.json'))
parser.add_argument('--seconds',type=float,default=12.)
parser.add_argument('--tracking-only',action='store_true')
parser.add_argument('--report')
args=parser.parse_args()
config=json.loads(Path(args.config).read_text())
tracking=camera=None
report={}
try:
    tracking=OptiTrack(config['optitrack'])
    tracking.check_server_version()
    if not args.tracking_only:
        camera=CameraFeed(config['camera'])
    start=time.monotonic()
    while time.monotonic()-start<args.seconds:
        frame=tracking.latest()
        report={'natnet_clock':tracking.clock.mapping.status(),
                'natnet_frame':frame['frame'] if frame else None,
                'natnet_exposure_ticks':frame.get('exposure_ticks') if frame else None,
                'natnet_parse_errors':tracking.errors}
        if camera:
            report.update({'gap_clock':camera.clock.mapping.status(),
                           'camera_frames':camera.latest[0] if camera.latest else 0,
                           'camera_error':camera.error})
        print(json.dumps(report),flush=True)
        time.sleep(1.)
finally:
    if camera: camera.close()
    if tracking: tracking.close()
    if args.report: Path(args.report).write_text(json.dumps(report,indent=2))
