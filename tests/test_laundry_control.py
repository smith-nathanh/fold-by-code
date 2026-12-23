from dataclasses import fields, replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tasks.laundry.camera import CAMERA_Z, X, Y
from tasks.laundry.control import DECISION_S, Observation, Pick, motion, regulate
from tasks.laundry.depth import choose
from tasks.laundry.experiment import HZ
from tasks.laundry.extract import SPLITS, run
from tasks.laundry.scene import FINGER, Station, jaws


class ControlTest(unittest.TestCase):
    def test_visible_depth_selects_a_reachable_ridge(self):
        self.assertEqual({f.name for f in fields(Observation)},
                         {"rgb", "depth", "jaw_centers", "jaw_forces"})
        for sign in (-1, 1):
            height = np.zeros((len(Y), len(X)), dtype=np.float32)
            height[abs(Y) > .19] = .15
            height[90:130, 40:60] = .2
            height[110, 125] = .12
            height[(abs(Y[:, None] - .05) < .026) & (abs(X[None, :] - sign*.083) < .016)] = .054
            view = Observation(np.zeros((*height.shape, 3), dtype=np.uint8),
                               CAMERA_Z - height, np.zeros((2, 3)), np.zeros((2, 3)))
            pick = choose(view)
            self.assertAlmostEqual(pick.x, sign*.083, delta=.012)
            self.assertAlmostEqual(pick.y, .05, delta=.012)
            self.assertEqual(pick, choose(replace(view, rgb=255-view.rgb)))

    def test_bounded_motion_starts_at_observation_and_clears_rim(self):
        station = Station()
        initial = jaws(DECISION_S, station, drop=True)
        time = np.arange(180, 1171) / HZ
        pick = Pick(.12, -.155, .034, .018, force=5.)
        path = motion(pick, station, initial, time)
        np.testing.assert_allclose(path[0], initial, atol=1e-7)
        self.assertLess(np.linalg.norm(np.diff(path, axis=0), axis=2).max(), .01)
        low = path[:, :, 2]-FINGER[2] <= station.rim
        self.assertLess((abs(path[:, :, 1])+FINGER[1])[low].max(), station.half_y)
        self.assertTrue(((abs(path[:, :, 0])+FINGER[0] < station.half_x)
                         | (path[:, :, 0]-FINGER[0] > station.half_x+.016))[low].all())
        for unsafe in [dict(x=.121), dict(y=.16), dict(tip_z=-.1), dict(gap=np.nan), dict(force=50.)]:
            with self.assertRaises(ValueError):
                motion(replace(pick, **unsafe), station, initial, time)

    def test_force_feedback_responds_to_past_load_and_respects_limits(self):
        pick = Pick(0., 0., .035, .015, force=6.)
        current = jaws(1.2, Station(), gap=.031)
        minimum = jaws(1.2, Station(), gap=pick.gap)
        loaded = np.array([[-15, 0, 0], [15, 0, 0]])
        empty = np.zeros_like(loaded)
        self.assertGreater(regulate(pick, 1.2, minimum, current, loaded, HZ)[1, 0], current[1, 0])
        self.assertLess(regulate(pick, 1.2, minimum, current, empty, HZ)[1, 0], current[1, 0])
        np.testing.assert_allclose(regulate(pick, 1.2, minimum, minimum, empty, HZ), minimum)
        self.assertGreater(regulate(pick, 3., minimum, current, empty, HZ)[1, 0], current[1, 0])


class ExtractionRunnerTest(unittest.TestCase):
    def test_splits_are_disjoint_and_failures_stay_in_denominator(self):
        self.assertEqual(sum(map(len, SPLITS.values())), len(set().union(*SPLITS.values())))
        with tempfile.TemporaryDirectory() as folder, patch("tasks.laundry.extract.version", return_value="test"), \
                patch("tasks.laundry.extract.trial", side_effect=FloatingPointError("failure")) as trial:
            path = Path(folder)
            with self.assertRaises(ValueError):
                run(path, "train", "depth", 100)
            trial.assert_not_called()
            report = run(path, "test", "depth", 100)
            self.assertFalse(report["clean_transfer"])
            self.assertEqual(report["error"], "failure")
            self.assertTrue((path / "test/depth/nedo-drop-100.json").exists())
            self.assertFalse((path / "demos").exists())
            with self.assertRaises(FileExistsError):
                run(path, "test", "depth", 100)

    def test_only_clean_train_runs_export(self):
        with tempfile.TemporaryDirectory() as folder, patch("tasks.laundry.extract.version", return_value="test"), \
                patch("tasks.laundry.extract.trial", side_effect=lambda *a, **kw: {}), \
                patch("tasks.laundry.extract.score", return_value={"clean_transfer": True}) as grade, \
                patch("tasks.laundry.extract.export_demo") as export:
            path = Path(folder)
            run(path, "test", "depth", 104)
            run(path, "practice", "depth", 1)
            export.assert_not_called()
            run(path, "train", "depth", 6)
            export.assert_called_once()
            grade.return_value = {"clean_transfer": False}
            run(path, "train", "depth", 7)
            self.assertEqual(export.call_count, 1)


class ReportTest(unittest.TestCase):
    def test_prefix_matches_through_decision(self):
        from tasks.laundry.report import verify_pair
        state = np.arange(1171, dtype=float)
        fixed = dict(solver="nedo", case="drop", seed=100, hz=300, iterations=4,
                     time=state/300, boxes=Station().boxes(), finger_half=FINGER, triangles=[],
                     offsets=[0, 3, 6], rest=[], contact_capacity=[96, 128],
                     xyz=state, jaw_forces=state, jaws=state)
        depth = dict(fixed, decision_step=180, xyz=state.copy())
        depth["xyz"][181] += .01
        verify_pair(fixed, depth)
        depth["xyz"][180] += .01
        with self.assertRaisesRegex(ValueError, "unmatched xyz"):
            verify_pair(fixed, depth)
        with self.assertRaisesRegex(ValueError, "unmatched seed"):
            verify_pair(fixed, dict(depth, seed=101))

    def test_strain_during_drop_is_separate_from_actions(self):
        from tasks.laundry.report import phase_strain
        rest = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        xyz = np.repeat(rest[None], 182, axis=0)
        xyz[180] *= 1.2
        xyz[181] *= 1.1
        result = phase_strain(dict(hz=300, rest=rest, triangles=np.array([[0, 1, 2]]), xyz=xyz))
        self.assertAlmostEqual(result["pre_action_strain"], .2)
        self.assertAlmostEqual(result["action_strain"], .1)
