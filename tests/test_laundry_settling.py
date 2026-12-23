from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tasks.laundry import experiment
from tasks.laundry.control import DECISION_S
from tasks.laundry.report import gripper_metrics, schedule, settling_metrics, verify_pair, verify_rerun
from tasks.laundry.scene import Station, garments, jaws


class SettlingTest(unittest.TestCase):
    def test_original_captures_and_mixed_schedules(self):
        self.assertEqual(experiment.SETTLE_STEPS, round(DECISION_S * experiment.HZ))
        state = np.arange(182)
        fixed = dict(hz=300, iterations=4, case="drop", seed=101, solver="nedo",
                     time=state/300, boxes=[], finger_half=[], triangles=[], offsets=[],
                     rest=[], contact_capacity=[], xyz=state, jaw_forces=state, jaws=state)
        self.assertEqual(schedule(fixed), (4, 180, 4))
        guided = dict(fixed, decision_step=180, settle_steps=180, settle_iterations=4)
        verify_pair(fixed, guided)
        with self.assertRaisesRegex(ValueError, "unmatched settling schedule"):
            verify_pair(fixed, dict(guided, settle_iterations=8))
        with self.assertRaisesRegex(ValueError, "invalid settling schedule"):
            schedule(dict(guided, settle_steps=179))

    def test_changed_settling_may_change_the_pick_but_never_the_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            old, new = Path(tmp)/"old", Path(tmp)/"new"
            base = Path("test/depth/nedo-drop-100")
            for root in (old, new):
                (root / base).parent.mkdir(parents=True)
            row = dict(split="test", controller="depth", seed=100, versions={}, settle_steps=2)
            (old / base).with_suffix(".json").write_text(json.dumps(row))
            data = dict(hz=300, iterations=4, case="drop", seed=100, solver="nedo",
                        time=np.arange(4)/300, boxes=[], finger_half=[], triangles=[], offsets=[],
                        rest=[], contact_capacity=[], xyz=np.zeros(4), jaws=np.zeros(4))
            np.savez(old / base, **data)
            data["xyz"][1:] = 1
            data["jaws"][3] = 1
            np.savez(new / base, **data)
            verify_rerun(old, new, [row])
            data["jaws"][2] = 1
            np.savez(new / base, **data)
            with self.assertRaisesRegex(ValueError, "prescribed jaw motion"):
                verify_rerun(old, new, [row])
            data["xyz"][0] = 1
            np.savez(new / base, **data)
            with self.assertRaisesRegex(ValueError, "initial cloth"):
                verify_rerun(old, new, [row])

    def test_impact_excludes_initial_shape_and_speed_excludes_actions(self):
        rest = np.eye(3)
        xyz = rest[None] + np.arange(182)[:, None, None] * np.array([.001, 0., 0.])
        xyz[0] *= 1.20
        xyz[48] *= 1.05
        xyz[181] *= 1.50
        stats = settling_metrics(dict(hz=300, xyz=xyz, rest=rest, offsets=[0, 2, 3],
                                      triangles=np.array([[0, 1, 2]])))
        self.assertAlmostEqual(stats["upper_p99_height_mm"], 1000.)
        self.assertAlmostEqual(stats["impact_strain"], .05)
        self.assertAlmostEqual(stats["settling_drift_mm"], 30.)
        self.assertAlmostEqual(stats["settling_speed_mm_s"], 300.)

    def test_gripper_diagnostics_separate_translation_closure_and_signed_squeeze(self):
        jaws = np.zeros((3, 2, 3))
        jaws[:, :, 0] = [[-.04, .04], [-.03, .03], [-.02, .02]]
        jaws[2, :, 2] = .01
        forces = np.zeros((3, 2, 2, 3))
        forces[0, :, :, 0] = [[-1, 2], [-3, 6]]
        forces[1, :, :, 1] = 100
        stats = gripper_metrics(dict(hz=100, jaws=jaws, jaw_forces=forces))
        self.assertAlmostEqual(stats["peak_midpoint_accel_m_s2"], 100.)
        self.assertAlmostEqual(stats["peak_gap_speed_m_s"], 2.)
        self.assertAlmostEqual(stats["peak_squeeze_N"], 6.)

    def test_empty_budget_rejected_before_building_solver(self):
        with self.assertRaisesRegex(ValueError, "positive integer"):
            experiment.simulate("nedo", None, None, None, settle_iterations=0)

    @unittest.skipUnless(find_spec("newton_neural") and find_spec("newton"), "optional CPU sim environment")
    def test_solver_switches_after_observation_without_reset(self):
        from newton_neural.nedo import SolverNeDO

        station = Station()
        trajectory = np.stack([jaws(t, station, drop=True) for t in np.arange(5)/experiment.HZ])
        original = SolverNeDO.step
        calls = []

        def record(solver, *args, **kwargs):
            calls.append((id(solver), solver.iterations))
            return original(solver, *args, **kwargs)

        with patch.object(experiment, "SETTLE_STEPS", 2), patch.object(SolverNeDO, "step", record):
            out = experiment.simulate("nedo", station, garments(0, drop=True), trajectory,
                                      settle_iterations=experiment.SETTLE_ITERATIONS)
        self.assertEqual(len({instance for instance, _ in calls}), 1)
        self.assertEqual([budget for _, budget in calls], [8, 8, 4, 4])
        self.assertEqual((out["settle_iterations"], out["settle_steps"], out["iterations"]), (8, 2, 4))
