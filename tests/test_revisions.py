import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from foldkit.revisions import policy_revision


class PolicyRevisionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.workspace = Path(temp.name).resolve()
        self.work = self.workspace / "work"
        self.work.mkdir()
        self.git("init", "-q")
        self.git("config", "user.name", "Test")
        self.git("config", "user.email", "test@localhost")
        client = self.workspace / "foldkit"
        client.mkdir()
        (client / "__init__.py").write_text("API = 'public'")
        (self.workspace / "session.json").write_text("{}")

    def git(self, *args):
        return subprocess.check_output(["git", "-C", str(self.work), *args], text=True).strip()

    def test_runs_committed_files_and_preserves_working_tree_and_index(self):
        (self.work / "fold.py").write_text("from foldkit import API\nprint(API, 'old')")
        (self.work / "points.txt").write_text("1 2 3")
        self.git("add", "-A")
        self.git("commit", "-qm", "First policy")
        first = self.git("rev-parse", "HEAD")
        (self.work / "fold.py").write_text("print('new')")
        self.git("commit", "-qam", "Second policy")
        (self.work / "fold.py").write_text("print('staged')")
        self.git("add", "fold.py")
        (self.work / "fold.py").write_text("print('draft')")
        (self.work / "notes.txt").write_text("untracked")
        before = self.git("status", "--porcelain")

        with policy_revision(self.work, "HEAD~1") as (commit, run_dir):
            self.assertEqual(commit, first)
            result = subprocess.check_output(
                [sys.executable, "-m", "work.fold"], cwd=run_dir, text=True,
                env={**os.environ, "PYTHONPATH": str(run_dir)},
            )
            self.assertEqual(result.strip(), "public old")
            self.assertEqual((run_dir / "work" / "points.txt").read_text(), "1 2 3")
            self.assertFalse((run_dir / "work" / "notes.txt").exists())
            self.assertEqual((run_dir / "session.json").read_text(), "{}")
            self.assertTrue((run_dir / "scratch").is_dir())
        self.assertFalse(run_dir.exists())
        self.assertEqual(self.git("status", "--porcelain"), before)
        self.assertEqual(self.git("show", ":fold.py"), "print('staged')")
        self.assertEqual((self.work / "fold.py").read_text(), "print('draft')")

    def test_invalid_ref_and_external_link_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown work/ commit"):
            with policy_revision(self.work, "nonexistent"):
                self.fail()
        (self.work / "outside.py").symlink_to(self.workspace / "draft.py")
        self.git("add", "-A")
        self.git("commit", "-qm", "External link")
        with self.assertRaisesRegex(ValueError, "outside committed work"):
            with policy_revision(self.work, "HEAD"):
                self.fail()
        self.assertEqual(list((self.workspace / "scratch").iterdir()), [])

    def test_internal_data_links_work_but_linked_python_cannot_be_verified(self):
        (self.work / "source.txt").write_text("42")
        (self.work / "data.txt").symlink_to("source.txt")
        self.git("add", "-A")
        self.git("commit", "-qm", "Include data")
        with policy_revision(self.work, "HEAD") as (_, directory):
            self.assertEqual((directory / "work" / "data.txt").read_text(), "42")
        (self.work / "fold.py").symlink_to("source.txt")
        self.git("add", "-A")
        self.git("commit", "-qm", "Link entrypoint")
        with self.assertRaisesRegex(ValueError, "regular files"):
            with policy_revision(self.work, "HEAD"):
                self.fail()


class ClientWorkspaceAndTimeTests(unittest.TestCase):
    def test_work_dir_and_trial_remaining_fields_from_work_dir(self):
        import json
        import time
        from unittest.mock import MagicMock, patch
        from foldkit.client import Robot

        with TemporaryDirectory() as tmp:
            workspace = Path(tmp).resolve()
            work = workspace / "work"
            work.mkdir()
            subprocess.run(["git", "-C", str(work), "init", "-q"], check=True)
            (workspace / "session.json").write_text(json.dumps({"deadline_unix": time.time() + 1200.0}))
            old_cwd = Path.cwd()
            try:
                for sub in (workspace, work):
                    os.chdir(sub)
                    self.assertEqual(Robot._work_dir(), work)

                os.chdir(work)
                robot = Robot("http://127.0.0.1:1")
                start_obs = {"episode": 3, "step": 0, "done": False, "start_index": 3,
                             "episodes_left": 24, "practice_category": "top_short", "practice_garment_index": 0}
                end_obs = {"episode": 3, "done": True, "reason": "success", "targets_issued": 299,
                           "episodes_left": 24, "fold_checks": {"passed": [True], "distances": [0.5], "scored_step": 299}}
                fake_run = MagicMock(returncode=0, stdout="ok\n", stderr="")
                with patch.object(robot, "_post", side_effect=[{"action_budget": 600}, start_obs, end_obs]), \
                     patch("foldkit.client.subprocess.run", return_value=fake_run):
                    res = robot.trial()
                self.assertEqual(res["reason"], "success")
                self.assertEqual(res["episodes_left"], 24)
                self.assertGreater(res["session_seconds_left"], 1100.0)
            finally:
                os.chdir(old_cwd)
