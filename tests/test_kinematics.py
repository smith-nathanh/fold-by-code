import unittest

import numpy as np

from laundry_robot import Robot
from laundry_robot.kinematics import _tip_and_jacobian
from laundry_robot.motion_check import lift_problems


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


class LiftCheckTest(unittest.TestCase):
    def test_level_moves_are_judged_in_any_heading(self):
        turned = {"up": [0, 0, 10], "x": [6, 8, 0], "y": [-8, 6, 0]}
        self.assertEqual(lift_problems({"left": turned, "right": turned}), [])

    def test_wrong_moves_are_reported(self):
        good = {"up": [0, 0, 10], "x": [10, 0, 0], "y": [0, 10, 0]}
        for name, bad in (("up", [0, 5, 5]), ("x", [5, 0, 0]), ("x", [9, 0, 5]), ("y", [0, -10, 0])):
            with self.subTest(move=name, measured=bad):
                self.assertTrue(lift_problems({"left": {**good, name: bad}}))


class PathTest(unittest.TestCase):
    rest = [-1.2366, -1.6787, 1.4907, 1.0524, -0.0848, -0.0119,
            1.2362, -1.6787, 1.4907, 1.0524, -0.0848, -0.0119]

    def tip(self, joints, arm):
        return np.array(Robot.fk(joints, arm)["position"])

    def test_absolute_goal_and_pose(self):
        goal = self.tip(self.rest, "left") + [.05, -.04, .06]
        target = Robot.ik_to(self.rest, "left", goal)
        self.assertLess(np.linalg.norm(self.tip(target, "left") - goal), .0005)
        self.assertEqual(target[5:], self.rest[5:])
        orientation = np.array(Robot.fk(target, "left")["orientation"])
        np.testing.assert_allclose(orientation @ orientation.T, np.eye(3), atol=1e-9)

    def test_joint_path_eases_to_the_end(self):
        end = [x + .3 for x in self.rest]
        rows = Robot.joint_path(self.rest, end, 20)
        self.assertEqual(len(rows), 20)
        np.testing.assert_allclose(rows[-1], end)
        steps = np.abs(np.diff([self.rest] + rows, axis=0))[:, 0]
        self.assertLess(steps[0], steps[9])
        self.assertLess(steps[-1], steps[9])

    def test_cartesian_path_is_straight_for_both_arms(self):
        goals = {arm: (self.tip(self.rest, arm) + [.06, .03 * sign, .05]).tolist()
                 for arm, sign in (("left", -1), ("right", 1))}
        rows = Robot.cartesian_path(self.rest, goals, 25, ease=False)
        for arm in goals:
            start = self.tip(self.rest, arm)
            line = np.array(goals[arm]) - start
            for i, row in enumerate(rows, 1):
                self.assertLess(np.linalg.norm(self.tip(row, arm) - start - line * i / 25), .001)
        self.assertEqual([row[5] for row in rows], [self.rest[5]] * 25)
