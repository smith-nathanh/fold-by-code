import unittest
from math import cos, pi, sin

import numpy as np

from tasks.laundry.workcell import BASES, pad_geometry, pad_length, targets, vertical_ik


def forward(base, angles, length):
    """Independent forward check using the six standard UR10e DH transforms."""
    frame = np.eye(4)
    frame[:3, 3] = base
    for q, a, d, alpha in zip(angles, [0, -.6127, -.57155, 0, 0, 0],
                              [.1807, 0, 0, .17415, .11985, .11655+length],
                              [pi/2, 0, 0, pi/2, -pi/2, 0], strict=True):
        c, s, ca, sa = cos(q), sin(q), cos(alpha), sin(alpha)
        frame = frame @ np.array([[c, -s*ca, s*sa, a*c], [s, c*ca, -c*sa, a*s],
                                  [0, sa, ca, d], [0, 0, 0, 1]])
    return frame


class WorkcellTest(unittest.TestCase):
    def test_closing_changes_the_tool_length(self):
        gap, length = pad_geometry(0)
        self.assertAlmostEqual(gap, .140575)
        self.assertAlmostEqual(length, .176754)
        self.assertAlmostEqual(pad_length(.012)-pad_length(.120), .0175, places=4)
        for bad in (-.001, .16):
            with self.assertRaises(ValueError):
                pad_length(bad)

    def test_downward_targets_and_joint_ranges(self):
        for gap in (.012, .12):
            length = pad_length(gap)
            for name, xyz in targets():
                possible = []
                for base in BASES:
                    solutions = list(vertical_ik(base, xyz, length))
                    possible.append(bool(solutions))
                    for angles in solutions:
                        self.assertLessEqual(abs(angles[2]), pi)
                        self.assertLessEqual(max(map(abs, angles)), 2*pi)
                        frame = forward(base, angles, length)
                        np.testing.assert_allclose(frame[:3, 3], xyz, atol=1e-8)
                        np.testing.assert_allclose(frame[:3, 2], [0, 0, -1], atol=1e-8)
                self.assertTrue(any(possible), name)
                if name in ('centre handoff', 'folding surface', 'inward support'):
                    self.assertTrue(all(possible), name)
                if name in ('stack centre', 'stack near edge'):
                    self.assertEqual(possible, [False, True])
                if name.startswith('basket'):
                    self.assertTrue(possible[0])

    def test_rejects_infeasible_vertical_targets(self):
        for target in ((0, 0, 0), (0, 2, 0), (.6, -.2, 1.8)):
            self.assertFalse(list(vertical_ik((0, 0, 0), target, .2)))
