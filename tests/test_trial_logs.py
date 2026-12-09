from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from foldkit import Robot
from foldkit.logs import MAX_LOG_BYTES


class TrialLogTests(unittest.TestCase):
    def run_revision(self, workspace):
        robot = Robot()
        end = {"episode": 7, "done": True, "reason": "budget", "targets_issued": 4}
        with patch.object(robot, "observe", return_value=end):
            return robot._execute_trial({"episode": 7}, {}, "work.fold", None, 5, False,
                                        "fedcba987654", workspace)

    def test_revision_logs_survive_checkout_cleanup_and_preserve_output_before_the_tail(self):
        with TemporaryDirectory() as tmp:
            scratch = Path(tmp, "scratch")
            scratch.mkdir()
            with TemporaryDirectory(dir=scratch, prefix="policy-") as temp:
                workspace = Path(temp)
                (workspace / "work").mkdir()
                (workspace / "work/fold.py").write_text(
                    "import sys\nprint('first observation')\nprint('x' * 1700)\n"
                    "print('policy warning', file=sys.stderr)\n")
                local = workspace / "scratch"
                local.mkdir()
                (local / "fold_last.log").write_text("from grasp to release\n")
                (local / "views").mkdir()
                (local / "views/trajectory.txt").write_text("trajectory\n")
                (local / "fixture.npz").write_bytes(b"archive")
                (local / "oversized.log").write_bytes(b"0" * (MAX_LOG_BYTES + 1))
                (local / "outside.txt").symlink_to(Path(tmp))
                (local / "linked.log").symlink_to(local / "fold_last.log")
                result = self.run_revision(workspace)

            logs = Path(result["log_dir"])
            self.assertEqual(result["returncode"], 0)
            self.assertNotIn("first observation", result["stdout"])
            self.assertEqual(logs.parent, scratch)
            self.assertTrue(logs.name.startswith("trial-7-fedcba98-"))
            self.assertEqual((logs / "stdout.log").read_text(), "first observation\n" + "x" * 1700 + "\n")
            self.assertEqual((logs / "stderr.log").read_text(), "policy warning\n")
            self.assertEqual((logs / "scratch/fold_last.log").read_text(), "from grasp to release\n")
            self.assertEqual((logs / "scratch/views/trajectory.txt").read_text(), "trajectory\n")
            self.assertEqual(sorted(p.name for p in (logs / "scratch").iterdir()), ["fold_last.log", "views"])

    def test_timeout_keeps_bounded_streams_and_ignores_replaced_scratch_root(self):
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp, "policy-test")
            workspace.mkdir()
            outside = Path(tmp, "outside")
            outside.mkdir()
            (outside / "external.log").write_text("private")
            (workspace / "scratch").symlink_to(outside, target_is_directory=True)
            timeout = subprocess.TimeoutExpired(["work.fold"], 5,
                                                output=b"begin" + b"x" * MAX_LOG_BYTES + b"end")
            with patch("foldkit.client.subprocess.run", side_effect=timeout):
                result = self.run_revision(workspace)
            self.assertIsNone(result["returncode"])
            logs = Path(result["log_dir"])
            output = (logs / "stdout.log").read_bytes()
            self.assertLessEqual(len(output), MAX_LOG_BYTES)
            self.assertTrue(output.startswith(b"begin"))
            self.assertIn(b"[output truncated]", output)
            self.assertTrue(output.endswith(b"end"))
            self.assertFalse((logs / "scratch").exists())
