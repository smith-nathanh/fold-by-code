import unittest

import numpy as np

from tasks.laundry.camera import CAMERA_Z, X, Y, observe
from tasks.laundry.scene import FINGER, Station


class OverheadCameraTest(unittest.TestCase):
    def test_basket_calibration_and_depth_convention(self):
        rgb, depth = observe([], [], [0], Station().boxes(), [], FINGER)
        self.assertEqual(rgb.shape, (220, 240, 3))
        self.assertEqual(depth.shape, (220, 240))
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertEqual(depth.dtype, np.float32)
        np.testing.assert_allclose(X[[0, -1]], [-.239, .239])
        np.testing.assert_allclose(Y[[0, -1]], [.219, -.219])
        np.testing.assert_allclose(np.diff(X), .002)
        np.testing.assert_allclose(np.diff(Y), -.002)
        self.assertAlmostEqual(depth[110, 120], CAMERA_Z)
        self.assertAlmostEqual(depth[110, 229], CAMERA_Z - Station.rim)
        self.assertAlmostEqual(depth[0, 0], CAMERA_Z + .02)

    def test_interpolated_surface_and_occlusion(self):
        # Two opposite slopes, occupying the same triangle in projection.
        # The visible cloth changes midway across their shared footprint.
        xyz = np.array([[-.04, -.04, .02], [.04, -.04, .10], [0, .04, .06],
                        [-.04, -.04, .10], [.04, -.04, .02], [0, .04, .06]])
        faces = np.array([[0, 1, 2], [5, 4, 3]])
        for order in [faces, faces[::-1]]:
            rgb, depth = observe(xyz, order, [0, 3, 6], Station().boxes(), [], FINGER)
            for col, color in [(113, [235, 111, 49]), (125, [39, 113, 183])]:
                self.assertAlmostEqual(depth[110, col], CAMERA_Z - (.06 + abs(X[col])))
                np.testing.assert_array_equal(rgb[110, col], color)
            # Clearly outside the triangle but inside its bounding rectangle.
            self.assertAlmostEqual(depth[93, 134], CAMERA_Z)

    def test_solid_jaw_and_rim_hide_surfaces(self):
        xyz = [[.1, -.05, .05], [.24, -.05, .05], [.2, .06, .05]]
        args = (xyz, [[0, 1, 2]], [0, 3], Station().boxes())
        rgb, depth = observe(*args, [[.17, 0, .3]], FINGER)
        self.assertAlmostEqual(depth[110, 205], CAMERA_Z - (.30 + FINGER[2]))
        np.testing.assert_array_equal(rgb[110, 205], [61, 80, 99])
        self.assertAlmostEqual(depth[110, 218], CAMERA_Z - .05)
        # Wall overlaps fabric at (.215, -.027).
        self.assertAlmostEqual(depth[123, 227], CAMERA_Z - Station.rim)

    def test_hidden_and_edge_on_faces_do_not_affect_camera(self):
        xyz = np.array([[-.02, -.02, .06], [.02, -.02, .06], [0, .02, .06]])
        others = np.vstack([xyz - [0, 0, .01], xyz + [.8, 0, 0], xyz * [1, 0, 1]])
        base = observe(xyz, [[0, 1, 2]], [0, 3], [], [], FINGER)
        with np.errstate(divide="raise", invalid="raise"):
            full = observe(np.vstack([xyz, others]), np.arange(12).reshape(-1, 3),
                           [0, 3, 12], [], [], FINGER)
        for a, b in zip(base, full, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_work_surface_view(self):
        station = Station()
        rgb, depth = observe([], [], [0], station.boxes(), [], FINGER,
                             x=X+station.landing, y=Y[::2])
        self.assertEqual(rgb.shape, (110, 240, 3))
        np.testing.assert_allclose(depth, CAMERA_Z - station.table)
        with self.assertRaisesRegex(ValueError, "pixel grids"):
            observe([], [], [0], station.boxes(), [], FINGER, y=Y[::-1])
