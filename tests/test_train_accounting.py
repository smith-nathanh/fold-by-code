import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from foldkit.bridge import Session
from foldkit.train_accounting import summarize_practice


class TrainAccountingTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write_log(self, name, *events):
        folder = self.root / name
        folder.mkdir()
        (folder / "episode.jsonl").write_text("".join(json.dumps(e)+"\n" for e in events))
        return folder

    def test_usage_across_restarts_and_resumes(self):
        task = dict(garment_name="private-shirt", seed=125)
        pose = [1, 2, 3, 4, 5, 6]
        first = self.write_log("first",
            dict(event="start", episode=0, task=task),
            dict(event="progress", step=0),
            dict(event="episode_end", episode=0, reason="reset", targets_issued=0),
            dict(event="start", episode=1, task=task),
            dict(event="start", episode=1, task=task, restarted=True),
            dict(event="reset", episode=1, garment_info={"object_initial_pose": {"Garment": pose}}),
            dict(event="submit", targets=[[0]*12]*30),
            dict(event="episode_end", episode=1, reason="reset", targets_issued=12),
            dict(event="start", episode=2, task=task),
            dict(event="episode_end", episode=2, reason="simulator_reset_stall_120s", targets_issued=0))
        second = self.write_log("second",
            dict(event="start", episode=0, task=dict(task, initial_pose=pose, seed=0)),
            dict(event="episode_end", episode=0, reason="success", targets_issued=29),
            dict(event="start", episode=1, task=dict(task, garment_name="other", initial_pose=pose)),
            dict(event="episode_end", episode=1, reason="budget", targets_issued=600))
        result = summarize_practice(iter([first, second, first]))
        self.assertEqual(result, dict(sessions=2, missing_sessions=0, episodes=5,
            observation_only_resets=1, other_zero_step_episodes=1, physical_attempts=3,
            robot_steps=641, unfinished_episodes=0, unique_garments=2, unique_placements=2,
            repeated_attempts=1, unidentified_attempts=0))
        self.assertNotIn("private-shirt", json.dumps(result))

    def test_interrupted_and_missing(self):
        folder = self.write_log("cut",
            dict(event="start", episode=0),
            dict(event="episode_end", episode=0, reason="reset", targets_issued=0),
            dict(event="start", episode=1), dict(event="progress", step=8))
        with (folder / "episode.jsonl").open("a") as f:
            f.write('{"event":"progress"')
        result = summarize_practice([folder, self.root / "missing"])
        self.assertEqual(result["missing_sessions"], 1)
        self.assertEqual(result["unfinished_episodes"], 1)
        self.assertEqual(result["other_zero_step_episodes"], 1)
        self.assertEqual(result["robot_steps"], 8)
        self.assertEqual(result["unidentified_attempts"], 1)
        self.assertEqual(result["repeated_attempts"], 0)

    def test_archives_and_log_only_sessions_share_placement_identity(self):
        session = Session("private", "top_long", 0, 600, io.StringIO(),
                          practice_pool={"top_long": ["private"]})
        legacy = self.write_log("legacy",
            dict(event="start", episode=0, task=session.task),
            dict(event="episode_end", episode=0, reason="budget", targets_issued=600))
        for name in ("archived", "duplicate"):
            folder = self.root / name / "experience" / "entry"
            folder.mkdir(parents=True)
            (folder / "meta.json").write_text(json.dumps(dict(
                session_id=session.practice_session_id, episode=0, steps=119,
                reason="success", garment_id=session.garment_id, placement_id=session.placement_id)))
        result = summarize_practice([legacy, self.root / "archived", self.root / "duplicate"])
        self.assertEqual(result["robot_steps"], 719)
        self.assertEqual(result["sessions"], 2)
        self.assertEqual(result["unique_placements"], 1)
        self.assertEqual(result["repeated_attempts"], 1)

    def test_archive_completes_interrupted_log_without_double_counting(self):
        practice = self.write_log("live",
            dict(event="start", episode=0),
            dict(event="episode_end", episode=0, reason="reset", targets_issued=0),
            dict(event="start", episode=1), dict(event="progress", step=12))
        for index, reason, steps in [(0, "reset", 0), (1, "success", 89)]:
            folder = practice / "experience" / str(index)
            folder.mkdir(parents=True)
            (folder / "meta.json").write_text(json.dumps(dict(
                session_id="private", episode=index, steps=steps, frames=[0],
                reason=reason, garment_id="a", placement_id="b")))
        result = summarize_practice([practice])
        self.assertEqual(result["episodes"], 2)
        self.assertEqual(result["observation_only_resets"], 1)
        self.assertEqual(result["robot_steps"], 89)
        self.assertEqual(result["unfinished_episodes"], 0)
        self.assertEqual(result["physical_attempts"], 1)
