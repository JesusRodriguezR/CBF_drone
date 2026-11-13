"""Checks coordinate conventions, visibility semantics, and fixed anchor placement."""
import math
from pathlib import Path
import struct
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'PimientoAR'/'Content'/'Python'))
from optitrack_scene import camera_in_unreal, parse_natnet, AnchoredRows
from unreal_compositor import compose


class Registration(unittest.TestCase):
    def test_camera_mount_and_axis_conversion(self):
        camera = camera_in_unreal([1.,2.,3.], [0.,0.,0.,1.], [0.,-.003,.025])
        np.testing.assert_allclose(camera['camera_cm'], [302.5,-100.,199.7])
        np.testing.assert_allclose(camera['forward'], [1.,0.,0.])
        np.testing.assert_allclose(camera['up'], [0.,0.,1.])

    def test_mount_rotates_with_body(self):
        q = [0.,math.sin(math.pi/4),0.,math.cos(math.pi/4)]
        camera = camera_in_unreal([0.,0.,0.], q, [0.,-.003,.025])
        np.testing.assert_allclose(camera['camera_cm'], [0.,-2.5,-.3], atol=1e-10)
        np.testing.assert_allclose(camera['forward'], [0.,-1.,0.], atol=1e-10)

    def test_marker_occlusion_and_body_validity_have_opposite_bit_zero_meanings(self):
        payload = struct.pack('<Iiii', 10,0,0,1)
        payload += struct.pack('<i3f4ffH',26,1,2,3,0,0,0,1,.001,1)
        payload += struct.pack('<ii',0,2)
        for marker,flags in ((50641,18),(50644,19)):
            payload += struct.pack('<I3ffHf',marker,1,0,2,.01,flags,.001)
        frame = parse_natnet(struct.pack('<HH',7,len(payload))+payload)
        self.assertTrue(frame['bodies'][26]['valid'])
        self.assertTrue(frame['markers'][50641]['visible'])
        self.assertFalse(frame['markers'][50644]['visible'])
        self.assertTrue(frame['markers'][50641]['free'])

    def test_rows_are_parallel_to_opti_z_and_do_not_move_with_marker_loss(self):
        cfg = {'rows':[{'marker_ids':[1,2,3]},{'marker_ids':[4,5]}],
               'plant_spacing_m':.5, 'ground_y_m':0., 'auto_anchor_five_free_markers':False}
        rows = AnchoredRows(cfg)
        points = [(1.,.1,0.),(1.02,.1,.5),(.98,.1,1.),(-1.,.1,0.),(-1.,.1,1.)]
        frame = {'markers':{i+1:{'position':p,'visible':True,'free':True} for i,p in enumerate(points)}}
        self.assertTrue(rows.latch(frame))
        before = np.asarray(rows.plants_cm())
        # UE X progresses with OptiTrack Z; UE Y and Z remain constant in a row.
        np.testing.assert_allclose(before[:3], [[0,-100,0],[50,-100,0],[100,-100,0]])
        rows.latch({'markers':{}})
        np.testing.assert_array_equal(before,rows.plants_cm())

    def test_transparent_render_leaves_background_unchanged(self):
        background = np.array([[[9,18,27],[1,2,3]]],dtype=np.uint8)
        rgba = np.array([[[0,0,0,0],[255,0,0,255]]],dtype=np.uint8)
        np.testing.assert_array_equal(compose(background,rgba), [[[9,18,27],[0,0,255]]])


if __name__ == '__main__':
    unittest.main()
