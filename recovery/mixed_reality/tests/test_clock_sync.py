"""Clock accuracy, uncertainty, source timestamps, reboot and wrap behavior."""
from collections import deque
from pathlib import Path
import struct
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'PimientoAR/Content/Python'))
from clock_sync import ClockMapping, GapClock
from optitrack_scene import OptiTrack, parse_natnet


def exchange(model, host, drift=0., up=.001, down=.001, origin=50000.):
    rate = 1+drift
    device = lambda t: origin+(t-1000.)*rate
    h4 = host+up+.0001+down
    model.add(host,device(host+up),device(host+up+.0001),h4)
    return h4,device


class ClockSync(unittest.TestCase):
    def test_four_timestamp_offset_and_drift(self):
        model = ClockMapping()
        for i in range(80):
            now,device = exchange(model,1000+i*.5,drift=.00012)
        estimate,bound = model.map(device(now-.01),now)
        self.assertLess(abs(estimate-(now-.01)),.0001)
        expected_rate_ppm = (1/1.00012-1)*1e6 # mapping is remote -> host
        self.assertLess(abs(model.status(now)['drift_ppm']-expected_rate_ppm),1.)
        self.assertLess(bound,.002)

    def test_asymmetric_delay_is_retained_in_uncertainty(self):
        model = ClockMapping()
        for i in range(10):
            now,device = exchange(model,1000+i*.25,up=.001,down=.009)
        estimate,bound = model.map(device(now),now)
        self.assertGreater(abs(estimate-now),.003)
        self.assertLessEqual(abs(estimate-now),bound)

    def test_congested_samples_do_not_move_low_delay_mapping(self):
        model = ClockMapping()
        for i in range(40):
            now,device = exchange(model,1000+i*.5)
        now,device = exchange(model,1020.,up=.15,down=.2)
        estimate,bound = model.map(device(now),now)
        self.assertLess(abs(estimate-now),.001)
        self.assertLess(bound,.003)

    def test_unlocked_expired_and_impossible_exchanges_never_fallback(self):
        model = ClockMapping()
        self.assertIsNone(model.map(1.,1000.))
        self.assertFalse(model.add(1.,100.,99.,1.1))
        for i in range(4):
            now,device = exchange(model,1000+i)
        self.assertIsNotNone(model.map(device(now),now))
        self.assertIsNone(model.map(device(now),now+6.))

    def test_gap_wrap_reboot_and_unmatched_response(self):
        fake = SimpleNamespace(add_callback=lambda callback:None)
        gap = GapClock(fake,start=False)
        header = SimpleNamespace(function=14,source=4,destination=3)
        def response(ticks,token):
            gap.pending=token
            wire=GapClock.RESPONSE.pack(b'CS01',token,ticks,(ticks+32)&0xffffffff,14000,33333)
            with patch('clock_sync.time.monotonic_ns',return_value=token+2000000):
                gap._packet(SimpleNamespace(header=header,payload=wire))
        response(0xffffff00,1000000000000)
        response(1000,1001000000000)
        self.assertGreater(gap.reference_ticks,0xffffffff)
        generation=gap.mapping.generation
        response(100,1002000000000)
        self.assertEqual(gap.mapping.generation,generation+1)
        self.assertEqual(len(gap.mapping.samples),1)
        gap.pending=42
        gap._packet(SimpleNamespace(header=header,payload=GapClock.RESPONSE.pack(b'CS01',43,200,232,14000,33333)))
        self.assertEqual(len(gap.mapping.samples),1)

    def test_pose_selection_uses_exposure_time_not_receive_time(self):
        tracker = OptiTrack.__new__(OptiTrack)
        tracker.lock=threading.Lock()
        tracker.config={'body_id':26}
        tracker.frequency=1000000
        model=ClockMapping()
        import time
        host=time.monotonic()
        for i in range(8):
            model.add(host-.1+i*.01,10.+i*.01,10.+i*.01,host-.1+i*.01+.002)
        target=model.map(10.04)[0]
        tracker.clock=SimpleNamespace(mapping=model)
        tracker.frames=deque([
            {'exposure_ticks':10030000,'received':host+100.,'bodies':{26:{'position':[0,0,0],'quaternion':[0,0,0,1],'valid':True}}},
            {'exposure_ticks':10050000,'received':host+100.1,'bodies':{26:{'position':[2,0,0],'quaternion':[0,0,0,1],'valid':True}}},
        ])
        pose=tracker.pose_at(target,.25)
        np.testing.assert_allclose(pose[0],[1,0,0],atol=1e-6)
        self.assertIsNone(tracker.pose_at(target-1.,.25))

    def test_natnet_high_resolution_exposure_trailer(self):
        payload=struct.pack('<Iiiiiiii',99,0,0,0,0,0,0,0)
        payload+=struct.pack('<IIdQQQHi',0,0,1.2,12345,12500,12600,0,0)
        frame=parse_natnet(struct.pack('<HH',7,len(payload))+payload)
        self.assertEqual(frame['exposure_ticks'],12345)
        self.assertEqual(frame['transmit_ticks'],12600)


if __name__=='__main__': unittest.main()
