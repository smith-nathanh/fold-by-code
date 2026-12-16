"""Check the Train garment-switch boundary without Isaac or PyTorch."""
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from foldkit.train_garment import TrainGarments
from foldkit.train_variation import draw


class ArmParkingTest(unittest.TestCase):
    def setUp(self):
        self.home = np.arange(12, dtype=np.float32) / 10
        common = SimpleNamespace(DUAL_ARM_HOME_POSITION=self.home)
        self.enterContext(patch.dict(sys.modules, {"scripts.utils.common": common}))
        self.names = ["Top_Short_Seen_0", "Top_Short_Seen_1"]
        self.env = SimpleNamespace(
            cfg=SimpleNamespace(garment_name=self.names[0]),
            garment_loader=Mock(), left_arm=Mock(), right_arm=Mock(),
            switch_garment=Mock(side_effect=self.check_switch),
        )
        self.arms = (self.env.left_arm, self.env.right_arm)
        for arm in self.arms:
            arm.data.default_joint_pos.new_tensor.side_effect = np.copy
        self.adapter = TrainGarments(self.env)
        self.addCleanup(self.adapter.folder.cleanup)

    def check_switch(self, name):
        # Called as soon as LeHome would start stepping physics.
        for arm, expected in zip(self.arms, self.home.reshape(2, 6)):
            pos, vel = arm.write_joint_state_to_sim.call_args.args
            np.testing.assert_array_equal(pos, expected[None, :])
            np.testing.assert_array_equal(vel, np.zeros_like(pos))
            np.testing.assert_array_equal(arm.set_joint_position_target.call_args.args[0], pos)
            np.testing.assert_array_equal(arm.set_joint_velocity_target.call_args.args[0], vel)
            arm.write_data_to_sim.assert_called_once_with()
            self.assertEqual(arm.method_calls[-1][0], "write_data_to_sim")
            arm.reset_mock()
        self.env.cfg.garment_name = name

    def test_same_name_variant_changes_and_demo_rebuild_after_parking(self):
        name = self.names[0]
        clean = dict(garment_name=name, garment_type="top_short")
        for seed in (100, 101):
            recipe = draw("shape", "top_short", name, seed, {"top_short": self.names})
            task = dict(clean, train_variant=recipe)
            self.adapter.select(task)
            self.adapter.select(dict(clean, train_variant=recipe.copy()))
            for arm in self.arms:
                self.assertFalse(arm.method_calls, "a retry should not park the arms")
        self.adapter.select(dict(clean, initial_pose=[0.] * 6))
        self.assertEqual(self.env.switch_garment.call_count, 3)

    def test_named_switch_parks_but_leaves_swap_to_upstream(self):
        task = dict(garment_name=self.names[1], garment_type="top_short")
        self.adapter.select(task)
        self.env.switch_garment.assert_not_called()
        self.env.switch_garment(self.names[1])
        self.adapter.select(task)
        self.env.switch_garment.assert_called_once_with(self.names[1])
        for arm in self.arms:
            self.assertFalse(arm.method_calls)

    def test_settled_check_reads_live_world_points_even_for_a_clean_garment(self):
        self.adapter.select(dict(garment_name=self.names[0], garment_type="top_short"))
        local = np.array([[0., 0., .53], [.1, .1, .53], [.1, 0., .53]])
        self.env.object = Mock()
        self.env.object.get_current_mesh_points.side_effect = [
            (local + [1., 0., 0.], local, None, None), (local, local, None, None)]
        self.assertEqual(self.adapter.placement_error(), "outside_workspace")
        self.assertIsNone(self.adapter.placement_error())

    def test_parking_failure_stops_rebuild_before_loading_a_new_recipe(self):
        self.env.right_arm.write_data_to_sim.side_effect = RuntimeError("flush failed")
        name = self.names[0]
        recipe = draw("shape", "top_short", name, 100, {"top_short": self.names})
        with self.assertRaisesRegex(RuntimeError, "flush failed"):
            self.adapter.select(dict(garment_name=name, garment_type="top_short", train_variant=recipe))
        self.env.switch_garment.assert_not_called()
        self.assertIsNone(self.adapter.recipe)
