"""Inter-sheet checks and admission of a higher-rate station trial."""
from importlib.util import find_spec
import unittest

import numpy as np

physics = find_spec("newton") and find_spec("mujoco") and find_spec("newton_neural")


@unittest.skipUnless(physics, "requires the CPU laundry physics environment")
class SheetTest(unittest.TestCase):
    def test_missing_or_failed_gate_blocks_station(self):
        from tasks.laundry.fidelity.layer_gate import required, evaluate
        from tasks.laundry.fidelity.fixtures import Setting
        rows = []
        for mm, n, test, args in required():
            result = dict(passed=True, hold=True, load_ok=True, force_ok=True, released=True,
                          residual_fraction=.001, normal_rms_fraction=.001,
                          slip_mm=[.02]*dict(args).get("layers", 0))
            rows.append(dict(setting=vars(Setting("nedo-layers", n, 2000, mm)),
                             test=test, args=dict(args), result=result))
        self.assertEqual(len(rows), 48)
        self.assertTrue(evaluate(rows)["ready"])
        for i in range(len(rows)):
            self.assertFalse(evaluate(rows[:i]+rows[i+1:])["ready"])
        with self.assertRaises(ValueError):
            evaluate(rows + rows[:1])
        rows[-1]["result"]["released"] = False
        self.assertFalse(evaluate(rows)["ready"])

    def test_extraction_requires_evidence(self):
        from tasks.laundry.fidelity.station import run
        with self.assertRaisesRegex(ValueError, "48 independent"):
            run(None, None, "nedo-layers", 64, .01, 2000)

    def test_component_areas_are_order_independent(self):
        from tasks.laundry.fidelity.intercloth import components
        faces = np.array([[0, 1, 2], [4, 5, 6], [1, 3, 2]])
        for f in (faces, faces[::-1]):
            group, size = components(f, np.ones(7))
            np.testing.assert_array_equal(size[group], [4, 4, 4, 4, 3, 3, 3])

    def test_pressure_and_action_reaction(self):
        from tasks.laundry.fidelity.sheets import compression
        from tasks.laundry.fidelity.fixtures import Setting
        for mm in (20, 10):
            for offset in (0, 3):
                result = compression(Setting("nedo-layers", 32, 2000, mm), offset)
                self.assertTrue(result["passed"], result)
                sample = result["values"][2]
                self.assertAlmostEqual(sample["force_N"], 6.48, delta=.001)
                self.assertLess(sample["imbalance_N"], .0001)

    def test_stick_and_slip(self):
        from tasks.laundry.fidelity.sheets import slide
        from tasks.laundry.fidelity.fixtures import Setting
        for ratio in (.9, 1.5):
            result = slide(Setting("nedo-layers", 32, 2000, 20), ratio)
            self.assertTrue(result["passed"], result)

    def test_history_expires_when_separated(self):
        from tasks.laundry.fidelity.sheets import panels
        from tasks.laundry.fidelity.fixtures import Setting
        rig, split, _ = panels(Setting("nedo-layers", 32, 2000, 20))
        rig.m.gravity.numpy()[:] = [4., 0., -9.81]
        for _ in range(15):
            rig.tick()
        history = rig.s.layers.history.numpy()
        self.assertGreater(abs(history).max(), 0.)
        rig.state.particle_q.numpy()[split:, 2] += .02
        rig.s.rebuild_bvh(rig.state)
        rig.tick()
        self.assertEqual(abs(history).max(), 0.)

    def test_lower_motion_ignores_drop_and_tracks_individual_vertices(self):
        from tasks.laundry.fidelity.pair import lower_motion
        xyz = np.zeros((40, 3, 3))
        xyz[:10, :, 2] = .30
        xyz[:, 2, 2] = .4
        xyz[10:, 0, 2] = .09
        xyz[37:, 1, 2] = .02
        data = dict(physics_hz=10, offsets=[0, 2, 3], xyz=xyz, time=np.arange(1, 41)/10)
        result = lower_motion(data)
        self.assertEqual(result["first_10mm_rise_s"], 3.8)
        self.assertIsNone(result["first_at_rim_s"])
        xyz[-1, 1, 2] = .13
        result = lower_motion(data)
        self.assertEqual(result["first_at_rim_s"], 4.)
        self.assertAlmostEqual(result["min_rim_margin_mm"], -10.)
        self.assertEqual(result["max_vertices_at_rim"], 1)

    def test_balance_uses_suspended_mass_and_preserves_legacy_captures(self):
        from tasks.laundry.yam_score import balance
        data = dict(rest=np.array([[0.,0,0],[0,0,0],[1,0,0],[0,1,0]]),
                    faces=np.array([[1,2,3]]), time=np.arange(4)*.01,
                    xyz=np.zeros((4,4,3)), wrench=np.zeros((4,1,6)))
        idx = np.array([2,3])
        self.assertAlmostEqual(balance(data, idx, 1)["weight_N"], .981)
        data["particle_mass"] = np.array([1., .025, .025, .025])
        data["wrench"][:, 0, 2] = -.075*9.81
        data["xyz"][-1, 0, 2] = .01
        result = balance(data, idx, 1)
        self.assertAlmostEqual(result["residual_weight_fraction"], 0.)
        self.assertEqual(data["particle_mass"][0], 1.)
        data["particle_mass"][-1] = np.nan
        with self.assertRaises(ValueError):
            balance(data, idx, 1)
