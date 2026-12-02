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

    def test_tilt_and_roll_targets(self):
        from laundry_robot.kinematics import cartesian_path, gripper_pose, gripper_tilt
        # Level and pointing away from the base at the zero pose.
        self.assertAlmostEqual(gripper_tilt([0]*12, "left"), np.pi / 2, places=4)
        goal = [.22, .04, .06]
        down = Robot.ik_to([0]*12, "right", goal, tilt=0, roll=.4)
        position, orientation = gripper_pose(down, "right")
        self.assertLess(np.linalg.norm(position - goal), .0005)
        self.assertLess(orientation[2, 2], -.9999)  # forward axis points straight down
        self.assertEqual(down[10], .4)
        self.assertEqual(down[:6], [0]*6)
        self.assertAlmostEqual(Robot.fk(down, "right")["tilt"], 0, delta=.006)
        leaning = Robot.ik_to(down, "right", goal, tilt=.5)
        self.assertAlmostEqual(gripper_tilt(leaning, "right"), .5, delta=.006)
        rows = cartesian_path(down, {"right": [.26, -.03, .03]}, 20, tilt=0, roll=.4)
        self.assertLess(max(abs(gripper_tilt(row, "right")) for row in rows), .006)
        self.assertLess(np.linalg.norm(gripper_pose(rows[-1], "right")[0] - [.26, -.03, .03]), .0005)
        with self.assertRaisesRegex(ValueError, "roll"):
            Robot.ik_to([0]*12, "left", goal, roll=4)

    def test_unreachable_goal(self):
        with self.assertRaisesRegex(ValueError, r"could not reach.*best position error"):
            Robot.ik({"joints": [0]*12}, "left", [0, 0, 2])

    def test_cartesian_path_interpolates_tilt_roll_and_gripper(self):
        from laundry_robot.kinematics import cartesian_path, gripper_tilt
        start = Robot.ik_to([0]*12, "right", [.22, .04, .06], tilt=0.0, roll=0.1)
        start[11] = 0.5
        rows = cartesian_path(start, {"right": [.25, .00, .08]}, 10, ease=False,
                              tilt=(None, 0.5), roll=(None, -0.3), gripper={"right": (None, -0.1)})
        self.assertEqual(len(rows), 10)
        self.assertAlmostEqual(gripper_tilt(rows[4], "right"), 0.25, delta=.01)
        self.assertAlmostEqual(gripper_tilt(rows[-1], "right"), 0.5, delta=.01)
        self.assertAlmostEqual(rows[-1][10], -0.3, places=6)
        self.assertAlmostEqual(rows[-1][11], -0.1, places=6)
        self.assertAlmostEqual(rows[4][11], 0.2, places=6)

    def test_rgb_decoding(self):
        import base64
        raw = bytes([10, 20, 30, 40, 50, 60])
        obs = {"images": {"top": {"base64": base64.b64encode(raw).decode(),
                                  "dtype": "uint8", "shape": [1, 2, 3]}}}
        arr = Robot.rgb(obs, "top")
        self.assertEqual(arr.shape, (1, 2, 3))
        self.assertEqual(arr.dtype, np.uint8)
        self.assertEqual(arr[0, 1].tolist(), [40, 50, 60])


class LiftCheckTest(unittest.TestCase):
    def test_level_moves_are_judged_in_any_heading(self):
        turned = {"up": [0, 0, 10], "x": [6, 8, 0], "y": [-8, 6, 0]}
        self.assertEqual(lift_problems({"left": turned, "right": turned}), [])

    def test_wrong_moves_are_reported(self):
        good = {"up": [0, 0, 10], "x": [10, 0, 0], "y": [0, 10, 0]}
        for name, bad in (("up", [0, 5, 5]), ("x", [5, 0, 0]), ("x", [9, 0, 5]), ("y", [0, -10, 0])):
            with self.subTest(move=name, measured=bad):
                self.assertTrue(lift_problems({"left": {**good, name: bad}, "right": good}))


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


class SceneTest(unittest.TestCase):
    # LeHome's configured layout: both arms yawed half a turn, camera on the right arm's base.
    half = .5 ** .5
    facts = {"left_base_position": [-.23, -.25, .5], "left_base_quat_wxyz": [half, 0, 0, half],
             "right_base_position": [.23, -.25, .5], "right_base_quat_wxyz": [half, 0, 0, half],
             "top_camera_position": [-.015, .19, 1.06],
             "top_camera_quat_ros_wxyz": [0, 0, -.9862856, .1650476],
             "top_camera_intrinsics": [[481.97, 0, 320], [0, 481.97, 240], [0, 0, 1]]}

    def test_frames_and_camera_round_trip(self):
        from laundry_robot.scene import Scene, decode_depth
        import base64
        scene = Scene(self.facts)
        # An arm's forward (+x) is toward the table (+y in the world).
        np.testing.assert_allclose(scene.to_world("right", [.1, .2, .05]), [.03, -.15, .55], atol=1e-9)
        # At the measured rest pose the grippers sit symmetrically, in the top corners of the image.
        tips = {arm: scene.to_world(arm, Robot.fk(PathTest.rest, arm)["position"]) for arm in ("left", "right")}
        np.testing.assert_allclose(tips["left"] * [-1, 1, 1], tips["right"], atol=.002)
        for arm, side in (("left", lambda u: u > 480), ("right", lambda u: u < 160)):
            u, v, _ = scene.pixel(tips[arm])
            self.assertTrue(side(u) and 0 <= v < 120, (arm, u, v))
        np.testing.assert_allclose(scene.to_base("left", scene.to_world("left", [.1, .2, .05])), [.1, .2, .05])
        # The view axis points down and toward the arms, meeting the table near the middle.
        axis = scene.camera_rotation[:, 2]
        self.assertLess(axis[2], -.9)
        self.assertLess(axis[1], 0)
        u, v, z = scene.pixel([-.015, -.003, .5])
        np.testing.assert_allclose([u, v], [320, 240], atol=1.5)
        # A level table at z = 0.5 rendered to depth comes back as that table.
        rows, cols = np.mgrid[0:480, 0:640]
        rays = np.stack([(cols - 320) / 481.97, (rows - 240) / 481.97, np.ones_like(cols, float)], -1)
        depth = (.5 - scene.camera_position[2]) / (rays @ scene.camera_rotation[2])
        image = {"base64": base64.b64encode((depth * 1000).astype(np.uint16).tobytes()).decode(),
                 "shape": [480, 640], "dtype": "uint16"}
        points, pixels = scene.cloud(decode_depth(image), stride=16)
        np.testing.assert_allclose(points[:, 2], .5, atol=.002)
        self.assertEqual(len(points), len(pixels))

    def test_missing_calibration_is_reported(self):
        from laundry_robot.scene import Scene
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            Scene({"left_base_position": [0, 0, 0]})
