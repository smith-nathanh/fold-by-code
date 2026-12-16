import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from foldkit import Robot
from foldkit.bridge import Session
from foldkit.experience import Dataset, evaluate, Episode, fit_classifier
from foldkit.eval_suite import render_dev_output, summarize_suite
from tests.test_bridge import observation


class ExperienceTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def session(self, **kwargs):
        return Session("private-shirt", "top_short", 0, 12, io.StringIO(), episodes=4,
                       practice_pool={"top_short": ["private-shirt", "other"]},
                       expose_checks=True, experience=self.root, **kwargs)

    def record(self, s, unstable=False):
        s.handle("/next_task", {})
        s.handle("/reset", {"placement_error": None})
        s.pending.extend([[.1]*12]*12)
        for step in range(13):
            obs = observation()
            obs.update(check_status=[False]*7, check_distances=[1.1]*7,
                       top_depth={"base64": "6AM=", "dtype": "uint16", "shape": [1, 1]})
            if unstable and step == 12:
                obs["observation.state"][1] = float("inf")
            s.handle("/infer", obs)
        robot = Robot()
        robot._post = s.handle
        return robot.dataset(category="top_short")[0]

    def test_online_and_offline(self):
        s = self.session()
        ep = self.record(s)
        self.assertEqual(ep.meta["frames"], [0, 10, 12])
        self.assertNotIn("private-shirt", str(ep.meta))
        self.assertNotIn("seed", ep.meta)
        self.assertEqual(len(ep.scores()), 1)
        self.assertEqual(len(ep.scores()[0]["passed"]), 4)
        self.assertEqual(ep.motion()["commands"], [[.1]*12]*12)
        self.assertIsNone(ep.motion()["samples"][0]["target"])
        self.assertEqual(ep.motion()["samples"][1]["target"], [.1]*12)
        self.assertIn("left", ep.motion()["samples"][1]["grippers"])
        self.assertAlmostEqual(ep.meta["diagnostics"]["tracking_mae_rad"], .1)
        self.assertEqual(ep.meta["diagnostics"]["hold_fraction"], 1)
        frame = ep.frame(10)
        self.assertEqual(Robot.depth(frame).tolist(), [[1.]])
        self.assertEqual(set(frame["images"]), {"top", "left", "right"})
        self.assertNotIn("fold_checks", frame)
        self.assertEqual(Dataset.open(self.root)[0].frame(10), frame)
        with self.assertRaises(ValueError):
            ep.frame(5)
        with self.assertRaises(ValueError):
            s.handle("/actor/dataset", {"id": ep.meta["id"], "file": "start.json"})
        with self.assertRaises(ValueError):
            s.handle("/actor/dataset", {"id": ep.meta["id"], "file": "../meta.json"})

    def test_replay_across_pool_reordering(self):
        ep = self.record(self.session())
        second = Session("other", "top_short", 0, 12, io.StringIO(), episodes=3,
                         practice_pool={"top_short": ["other", "private-shirt"]},
                         expose_checks=True, experience=self.root / "new", prior_experience=self.root)
        second.handle("/next_task", {})
        second.frame = {"frame": "ready"}
        second._wait_for_reset = lambda wanted, data: {}
        second.handle("/actor/reset", {"practice_start": ep.meta["id"]})
        task = second.handle("/next_task", {})
        self.assertEqual(task["garment_name"], "private-shirt")
        self.assertEqual(second.tasks[1]["garment_index"], 1)
        self.assertEqual(second.placement_id, ep.meta["placement_id"])
        second.episode_ended = "budget"
        second.history.extend([{"start_index": 1}]*3)
        with self.assertRaisesRegex(ValueError, "attempt limit"):
            second.handle("/actor/reset", {"practice_start": ep.meta["id"]})

    def test_held_out_and_trial_access(self):
        s = Session("shirt", "top_short", 0, 12, io.StringIO(), experience=self.root)
        with self.assertRaises(ValueError):
            s.handle("/actor/dataset", {})
        self.assertIsNone(s.archive)
        s = self.session()
        s.trial_id = "trial"
        with self.assertRaises(ValueError):
            s.handle("/actor/dataset", {}, trial_id="trial")

    def test_warning_counts_exclude_previous_trials_and_raw_text(self):
        from foldkit.diagnostics import Trace
        path = self.root / "sim.log"
        path.write_text("PhysX error: prior trial")
        trace = Trace(sim_log=path)
        trace.observe({"joints": [0]*12, "step": 0}, None)
        with path.open("a") as stream:
            stream.write("PhysX warning: private shirt")
        trace.capture_warnings()
        self.assertEqual(trace.warning_counts, {"physx warning": 1})

    def test_unstable_and_sheets(self):
        s = self.session(pictures=True)
        ep = self.record(s, True)
        diag = ep.meta["diagnostics"]
        self.assertEqual(diag["instability"]["invalid_joints"], [{"index": 1, "value": "inf"}])
        self.assertEqual(diag["instability"]["recent"][-1]["step"], 11)
        self.assertEqual(ep.meta["frames"][-1], 11)
        result = summarize_suite([dict(kind="top_short", garment="private-shirt", seed=1003,
                                       reason="simulator_unstable", steps=12,
                                       diagnostics=diag, sheet=s.trace.sheet())], "work.fold", "dev")
        text = render_dev_output(result, self.root / "DEV_FRAMES")
        self.assertNotIn("private-shirt", text)
        self.assertNotIn("1003", text)
        self.assertIn("1.100", text)
        self.assertIn("DEV_FRAMES/top_short-1.jpg", text)
        with Image.open(self.root / "DEV_FRAMES/top_short-1.jpg") as im:
            self.assertEqual(im.size, (720, 400))
        result["suite"] = "test"
        self.assertNotIn("DEV_FRAMES", render_dev_output(result, self.root))

    def test_learn_from_training_frames(self):
        from types import SimpleNamespace
        rows = [SimpleNamespace(meta={"frames": [0]}, success=x>0, frame=lambda step, x=x: {"joints": [x]})
                for x in (-3, -1, 1, 3)]
        predict = fit_classifier(rows, lambda f: f["joints"], step=0)
        self.assertTrue(predict({"joints": [2]}))
        self.assertFalse(predict({"joints": [-2]}))

    def test_geometry_ignores_disconnected_noise(self):
        import numpy as np
        from foldkit.diagnostics import geometry
        from unittest.mock import Mock
        x, y = np.mgrid[-60:61, -60:61]*.005
        z = ((abs(x)<=.1) & (abs(y)<=.15) | (x<-.25)).astype(float)*.01
        scene = Mock()
        scene.cloud.return_value = (np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1), None)
        stats = geometry({"depth": {"base64": "6AM=", "dtype": "uint16", "shape": [1, 1]}}, scene)
        self.assertAlmostEqual(stats["width_m"], .2, delta=.01)
        self.assertAlmostEqual(stats["length_m"], .3, delta=.01)

    def test_split_sampling_and_evaluation(self):
        ep = self.record(self.session())
        dataset = Dataset(Episode(dict(ep.meta, garment_id=g, placement_id=p, features={"x_m": x}),
                                  ep._read) for g, p, x in (
                                      ("a", "0", -.1), ("a", "0", -.1), ("a", "1", -.1), ("b", "2", .1)))
        train, valid = dataset.split()
        self.assertFalse({e.meta["garment_id"] for e in train} & {e.meta["garment_id"] for e in valid})
        self.assertEqual(dataset.sample().meta["placement_id"], "2")
        self.assertEqual(dataset.coverage()[0]["placements"], 2)
        self.assertEqual(evaluate(lambda f: False, valid, step=10)["accuracy"], 1)
        self.assertIsNone(evaluate(lambda f: True, valid, step=50)["accuracy"])


if __name__ == "__main__":
    unittest.main()
