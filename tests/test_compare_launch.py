from contextlib import chdir
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from foldkit import Robot
from foldkit.revisions import resolve_policy_revision
from tests import test_bridge


class CompareLaunchTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.workspace = Path(temp.name, "actor")
        prepare = Path(__file__).resolve().parents[1] / "scripts/prepare-actor.sh"
        subprocess.run(["bash", str(prepare), str(self.workspace)], check=True)
        self.work = self.workspace / "work"

    def commit(self, path, code):
        target = self.work / path
        target.parent.mkdir(exist_ok=True)
        target.write_text(code)
        subprocess.run(["git", "add", path], cwd=self.work, check=True)
        subprocess.run(["git", "commit", "-qm", path], cwd=self.work, check=True)
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.work, text=True).strip()

    def test_preflight_checks_both_commits_before_any_episode(self):
        valid = self.commit("fold.py", "print('policy')")
        robot = Robot()
        spec = {"practice_pool": {"pant_long": 1}, "max_attempts_per_start": 3}
        with chdir(self.workspace):
            for refs in (("HEAD~1", valid), (valid, "HEAD~1")):
                with self.subTest(refs=refs), patch.object(robot, "_post", return_value=spec) as post:
                    with self.assertRaisesRegex(ValueError, "HEAD~1.*no runnable work.fold"):
                        list(robot.compare(*refs, category="pant_long", garment_index=0))
                    post.assert_called_once_with("/actor/spec", {})

    def test_preflight_accepts_executable_package(self):
        self.commit("fold.py", "print('module')")
        self.commit("fold/__init__.py", "")
        with self.assertRaisesRegex(ValueError, "no runnable work.fold"):
            resolve_policy_revision(self.work, "HEAD")
        commit = self.commit("fold/__main__.py", "print('policy')")
        self.assertEqual(resolve_policy_revision(self.work, "HEAD"), commit)

    def test_import_failure_stops_batch_and_preserves_diagnostic(self):
        good = self.commit("fold.py", "from foldkit import Robot\nr = Robot()\no = r.observe()\n"
                                      "r.submit(o['frame'], [o['joints']])\n")
        bad = self.commit("fold.py", "import missing_policy_dependency\n")
        for refs, roles in [((bad, good), ["baseline"]), ((good, bad), ["baseline", "candidate"])]:
            def body(robot, tasks):
                rows = list(robot.compare(*refs, category="pant_long", garment_index=0))
                self.assertEqual([row["role"] for row in rows], roles)
                self.assertEqual(len(tasks), len(roles))
                if len(rows) == 2:
                    self.assertEqual(rows[0]["reason"], "budget")
                failure = rows[-1]
                self.assertEqual((failure["revision"], failure["steps"]), (bad, 0))
                self.assertNotEqual(failure["returncode"], 0)
                self.assertIn("ModuleNotFoundError", failure["stderr"])
                self.assertIn("comparison_stopped", failure)

            with self.subTest(roles=roles), chdir(self.workspace):
                test_bridge.DemosAndTrialTest().serve(
                    body, budget=1, episodes=5, work_dir=self.work,
                    verified_snapshots=self.workspace.parent / "verified")
