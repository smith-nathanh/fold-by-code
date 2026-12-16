import unittest

import numpy as np

from foldkit.placement import placement_error


class PlacementTest(unittest.TestCase):
    def setUp(self):
        x, y = np.meshgrid(np.linspace(-.15, .15, 9), np.linspace(-.1, .1, 9))
        self.points = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, .53)))

    def test_settled_with_a_raised_edge_and_partial_overhang(self):
        self.points[:9, 2] = .56
        self.points[9:18, 0] = -.45
        self.points.flags.writeable = False
        self.assertIsNone(placement_error(self.points))

    def test_empty_malformed_and_nonfinite_meshes(self):
        for mesh in (None, [], np.empty((0, 3)), [[1, 2], [3]], self.points.T):
            with self.subTest(mesh_type=type(mesh)):
                self.assertEqual(placement_error(mesh), "invalid_mesh")
        for axis, value in enumerate((np.nan, np.inf, -np.inf)):
            with self.subTest(axis=axis):
                invalid = self.points.copy()
                invalid[0, axis] = value
                self.assertEqual(placement_error(invalid), "nonfinite_mesh")

    def test_off_camera_even_at_table_height(self):
        # XY displacement from the empty-table reset in smoke job 11.
        for dx, dy in ((-1.04, -1.59), (.6, 0), (0, -.6), (0, .5)):
            with self.subTest(dx=dx, dy=dy):
                self.assertEqual(placement_error(self.points + [dx, dy, 0]), "outside_workspace")

    def test_fallen_airborne_and_collapsed(self):
        for dz in (-.1, .1):
            self.assertEqual(placement_error(self.points + [0, 0, dz]), "not_on_table")
        self.points[:, 0] = 0
        self.assertEqual(placement_error(self.points), "collapsed_mesh")

    def test_most_vertices_must_be_supported_and_visible_together(self):
        self.points[:30, 2] = .32
        self.points[30:60, 0] = -.5
        self.assertEqual(placement_error(self.points), "not_on_table")
