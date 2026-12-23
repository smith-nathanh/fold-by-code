"""Protocol and split regressions. Full physics smoke tests are documented separately."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tasks.laundry.extraction import agent, run
from tasks.laundry.extraction.policy import PolicyError, validate
from tasks.laundry.extraction.worker import Camera, pack, unpack


def observation():
    cam = Camera(np.zeros((2, 2, 3), np.uint8), np.ones((2, 2)), np.eye(3), np.eye(4))
    return dict(cameras=(cam, cam, cam), time=.6, qpos=np.zeros(16),
                qvel=np.zeros(16), command=np.zeros((2, 5)))


class ProtocolTest(unittest.TestCase):
    def test_split(self):
        loads = run.manifest()
        self.assertEqual(len(loads["practice"]), 100)
        self.assertEqual(len(loads["test"]), 20)
        self.assertFalse(set(loads["practice"]) & set(loads["test"]))
        self.assertTrue(all(1000 <= n < 2000 for n in loads["practice"]))
        self.assertTrue(all(2000 <= n < 3000 for n in loads["test"]))

    def test_only_observations(self):
        obs = observation()
        data = pack(dict(obs, seed=32, xyz=[], score=1))
        self.assertFalse({"seed", "xyz", "score"} & data.keys())
        restored = unpack(data)
        self.assertEqual(set(obs), set(restored))
        np.testing.assert_allclose(restored["cameras"][0].points(0, 1), [0, 1, 1])

    def test_action_constraints(self):
        cmd = np.zeros((2, 5))
        self.assertEqual(validate([[.002, cmd]], 47, 7499)[0][0], 1)
        for plan in (None, [[.003, cmd]], [[0, cmd]], [[15.002, cmd]], [[float("inf"), cmd]],
                     [[1, cmd[0]]], [[1, cmd+np.nan]], [[1, cmd+.096]], [[1]], [[1, cmd]]*49):
            with self.assertRaises(PolicyError):
                validate(plan, 0, 0)
        for moves, ticks in ((48, 0), (0, 7500)):
            with self.assertRaises(PolicyError):
                validate([[.002, cmd]], moves, ticks)

    def test_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"run"
            one = run.freeze(root, "a", "test", [1, 2])
            self.assertEqual(one, run.freeze(root, "a", "test", [1, 2]))
            for args in [("b", "test", [1, 2]), ("a", "practice", [1, 2]), ("a", "test", [1])]:
                with self.assertRaises(ValueError):
                    run.freeze(root, *args)

    def test_dense_export_covers_future_commands_once(self):
        from tasks.laundry.extraction.export import windows
        for ticks in (1, 50, 51, 7499, 7500):
            rows = list(windows(ticks))
            self.assertEqual(rows[0][0], 299)
            indices = [n for i, sl in rows for n in range(sl.start, sl.stop)]
            self.assertEqual(indices, list(range(300, 300+ticks)))

    def test_dense_export_rejects_failed_and_held_out(self):
        from tasks.laundry.extraction.export import verified
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split, success in (("practice", False), ("test", True)):
                run.save(root/"score.json", dict(split=split, success=success, demo=True,
                         benchmark=run.VERSION, geometry_ok=True, controlled=True))
                with self.assertRaises(ValueError):
                    verified(root)

    def test_agent_permissions(self):
        cmd = agent.command(Path("/tmp/attempt"))
        self.assertIn('permissions.practice.network.enabled=false', cmd)
        self.assertIn('--ignore-user-config', cmd)
        self.assertIn('forced_login_method="chatgpt"', cmd)
        self.assertNotIn("test/", str(cmd))

    def test_reject_invalid_requests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for bad in ({"index": -1}, {"index": 100}, {"index": True}, {"index": 1, "split": "test"}):
                run.save(root/"request.json", bad)
                with self.assertRaises(ValueError):
                    agent.request(root)
            run.save(root/"request.json", {"index": 0})
            (root/"policy.py").symlink_to(root/"request.json")
            with self.assertRaises(ValueError):
                agent.request(root)

    def test_budget_resume_and_feedback(self):
        calls = []

        def launch(work, log, seconds):
            n = len(calls)
            self.assertFalse((work/"loads.json").exists())
            if n:
                self.assertTrue((work/"previous"/"score.json").exists())
                self.assertEqual((work/"notes.md").read_text(), "notes")
            (work/"policy.py").write_text(str(n))
            (work/"notes.md").write_text("notes")
            run.save(work/"request.json", {"index": 99-n})

        def simulate(folder, split, index, source):
            calls.append((split, index))
            folder.mkdir()
            (folder/"policy.py").write_text(source)
            r = dict(split=split, index=index, policy_sha256=run.digest(source), success=False)
            run.save(folder/"score.json", r)
            return r

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for _ in range(2):
                agent.practice(root, 2, 60, launch, simulate)
            self.assertEqual(calls, [("practice", 99), ("practice", 98)])
            self.assertEqual((root/"frozen.py").read_text(), "1")
            with self.assertRaises(ValueError):
                agent.practice(root, 3, 60, launch, simulate)

    def test_paired_comparison_rejects_partial_and_mixed_policies(self):
        from tasks.laundry.extraction.compare import paired
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp)/"a", Path(tmp)/"b"
            ids = list(range(20))
            with self.assertRaises(ValueError):
                run.batch(a, "baseline", "test", ids[:-1])
            for root, source, wins in ((a, "a", [0, 3]), (b, "b", [0, 2, 4])):
                run.freeze(root, source, "test", ids)
                for i, seed in enumerate(run.manifest()["test"]):
                    folder = root/f"{i:03d}"
                    folder.mkdir()
                    run.save(folder/"score.json", dict(benchmark=run.VERSION, split="test",
                             policy_sha256=run.digest(source), seed=seed, index=i, success=i in wins))
            scores = paired(a, b)["success"]
            self.assertEqual(scores["candidate_only"], [2, 4])
            self.assertEqual(scores["baseline_only"], [3])
            self.assertEqual(scores["both"], 1)
            (b/"policy.py").write_text("changed")
            with self.assertRaises(ValueError):
                paired(a, b)

    def test_closed_loop_feedback_and_action_examples(self):
        from unittest.mock import Mock
        if not importlib.util.find_spec("PIL"):
            self.skipTest("requires Pillow")
        episode = Mock()
        episode.command = np.zeros((2, 5))
        first, second = observation(), observation()
        second["time"] = .8
        episode.observe.side_effect = [first, second, second]
        cmd = first["command"].copy()
        with tempfile.TemporaryDirectory() as tmp, patch.object(run, "decide") as fn:
            p = Path(tmp)
            fn.side_effect = [[[.2, cmd]], []]
            self.assertEqual(run.rollout(episode, "a", p, p), dict(moves=1, ticks=100))
            self.assertEqual(fn.call_args.args[1]["time"], .8)
            self.assertEqual(fn.call_args.args[2], 1)
            self.assertEqual(episode.move.call_count, 2)
            with np.load(p/"00.npz") as data:
                self.assertEqual(data["time"], .6)
                self.assertEqual(data["ticks"].tolist(), [100])
                self.assertEqual(data["targets"].shape, (1, 2, 5))
                self.assertFalse({"xyz", "seed", "score"} & set(data.files))

    def test_early_stop_and_interrupted_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"000").mkdir()
            run.save(root/"request-000.json", dict(index=1, source="a", notes=""))
            run.save(root/"request-001.json", None)
            agent.practice(root, 2, 60, launch=None, simulate=None)
            self.assertEqual((root/"frozen.py").read_text(), "a")
            self.assertIn("interrupted", (root/"history.json").read_text())

    def test_batch_resume_counts_failures(self):
        def fake(folder, split, i, source):
            folder.mkdir()
            r = dict(benchmark=run.VERSION, index=i, split=split, seed=run.manifest()[split][i],
                     policy_sha256=run.digest(source), success=False, error="timeout")
            run.save(folder/"score.json", r)
            return r
        with tempfile.TemporaryDirectory() as tmp, patch.object(run, "trial", side_effect=fake) as fn:
            root = Path(tmp)/"run"
            for _ in range(2):
                summary = run.batch(root, "x", "practice", [1, 3])
                self.assertEqual(summary["error"], 2)
                self.assertEqual(summary["success"], 0)
            self.assertEqual(fn.call_count, 2)


@unittest.skipUnless(importlib.util.find_spec("mujoco") and importlib.util.find_spec("newton"),
                     "requires laundry environment")
class ScoreTest(unittest.TestCase):
    def setUp(self):
        from tasks.laundry.extraction import score
        self.score = score
        self.x = np.tile([-.62, -.15, .022], (500, 4, 1))
        self.x[400:, :2] = [0., 0., .004]
        self.wrench = np.zeros((500, 3, 6))

    def placement(self):
        return self.score.placement(self.x, [0, 2, 4], self.wrench)

    def test_either_mesh_can_land(self):
        self.assertTrue(self.placement()["separated"])
        self.x = self.x[:, ::-1]
        self.assertTrue(self.placement()["separated"])
        self.assertEqual(self.placement()["landed"], [1])

    def test_transient_double_lift(self):
        self.x[370, 3, 2] = .13
        self.assertFalse(self.placement()["separated"])

    def test_release_and_whole_mesh(self):
        self.wrench[-100, 1, 0] = 1.
        self.assertFalse(self.placement()["separated"])
        self.wrench[:] = 0.
        self.x[-2, 1, 0] = -.51
        self.assertFalse(self.placement()["separated"])

    def test_reject_bad_start_and_double(self):
        self.x[249, 0, 2] = .17
        self.assertFalse(self.placement()["initially_contained"])
        self.x[249, 0, 2] = .02
        self.x[400:, 2:] = [0., 0., .01]
        self.assertFalse(self.placement()["separated"])

    def test_crossing_requires_same_continuous_pinch(self):
        held = np.ones(60, dtype=bool)
        x = np.linspace(-.48, -.41, 60)
        self.assertEqual(self.score.crossing_ticks(held, x), 60)
        self.assertEqual(self.score.crossing_ticks(held, x[::-1]), 0)
        held[30] = False
        self.assertEqual(self.score.crossing_ticks(held, x), 0)

    def test_geometry_and_contact_gates(self):
        good = dict(separated=True, pinch_ms=[0, 50], clearance_mm=1., geometry_stride=1,
                    buffers_clear=True, arm_contact_steps=0, inter_crossing_frames=0,
                    self_crossing_frames=0, box_intrusion_mm=0., capsule_intrusion_mm=0.,
                    peak_edge_ratio=1.1, peak_p99_abs_strain=.12)
        self.assertTrue(self.score.verdict(good.copy())["success"])
        for k, v in dict(pinch_ms=[48, 48], clearance_mm=-1, buffers_clear=False,
                         peak_p99_abs_strain=.151, capsule_intrusion_mm=3, arm_contact_steps=1,
                         inter_crossing_frames=1, geometry_stride=2).items():
            self.assertFalse(self.score.verdict({**good, k:v})["success"], k)

    def test_practice_only_candidates_require_independent_review(self):
        class Fake:
            def recording(self):
                return {}
        def play(episode, source, samples, folder):
            if samples:
                (samples/"00.npz").touch()
            return dict(moves=1)
        with tempfile.TemporaryDirectory() as tmp, patch("tasks.laundry.yam_drop.settle", return_value=Fake()), \
                patch.object(run, "rollout", side_effect=play), patch.object(run, "replay"), \
                patch.object(self.score, "score") as score:
            for split, success in (("practice", True), ("test", True), ("practice", False)):
                score.return_value = dict(success=success)
                folder = Path(tmp)/(split+str(success))
                row = run.trial(folder, split, 0, "policy")
                self.assertEqual(row["candidate"], split == "practice" and success)
                self.assertEqual(row["candidate"], (folder/"candidate"/"00.npz").exists())
                self.assertFalse(row["demo"])
                self.assertEqual(row["demo"], (folder/"demo"/"00.npz").exists())
