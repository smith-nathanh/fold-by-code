import unittest

import numpy as np

from laundry_robot import Robot
from laundry_robot.kinematics import _tip_and_jacobian


class KinematicsTest(unittest.TestCase):
    def test_pose_and_relative_offsets(self):
        arm = [.2, -.5, .4, .55, -.3, .1]
        joints = arm + arm
        # Independent homogeneous-transform calculation from the source URDF.
        reference = np.array([.30864111, -.05232721, .17144444])
        tip, _ = _tip_and_jacobian(arm[:5])
        np.testing.assert_allclose(tip, reference, atol=1e-8)
        for name, start in (("left", 0), ("right", 6)):
            with self.subTest(arm=name):
                delta = [.002, -.003, .01]
                target = Robot.ik({"joints": joints}, name, delta)
                tip, _ = _tip_and_jacobian(target[start:start+5])
                self.assertLess(np.linalg.norm(tip - reference - delta), .0005)
                self.assertEqual(target[:start], joints[:start])
                self.assertEqual(target[start+5:], joints[start+5:])

    def test_unreachable_goal(self):
        with self.assertRaisesRegex(ValueError, "could not reach"):
            Robot.ik({"joints": [0]*12}, "left", [0, 0, 2])
