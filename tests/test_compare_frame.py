from contextlib import chdir, contextmanager
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from foldkit import revisions
from tests import test_bridge


class CompareFrameTest(unittest.TestCase):
    def test_reset_during_checkout_cannot_replace_first_baseline_garment(self):
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp, "actor")
            prepare = Path(__file__).resolve().parents[1] / "scripts/prepare-actor.sh"
            subprocess.run(["bash", str(prepare), str(workspace)], check=True)
            work = workspace / "work"
            (work / "fold.py").write_text("from foldkit import Robot\n"
                                          "r = Robot()\no = r.observe()\n"
                                          "r.submit(o['frame'], [o['joints']])\n")
            subprocess.run(["git", "add", "fold.py"], cwd=work, check=True)
            subprocess.run(["git", "commit", "-qm", "test policy"], cwd=work, check=True)

            def body(robot, tasks):
                stage_revision = revisions.policy_revision

                @contextmanager
                def stage_while_other_terminal_resets(*args):
                    with stage_revision(*args) as staged:
                        robot.reset(category="top_long", garment_index=0)
                        yield staged

                with patch.object(revisions, "policy_revision", stage_while_other_terminal_resets):
                    rows = robot.compare("HEAD", "HEAD", category="pant_long", garment_index=0,
                                         pairs=1, fresh=0)
                    with self.assertRaisesRegex(RuntimeError, "starting frame has changed"):
                        next(rows)
                obs = robot.observe()
                self.assertEqual((obs["practice_category"], obs["episode"], obs["step"]), ("top_long", 1, 0))
                self.assertNotIn("trial_active", obs)
                self.assertEqual([t["garment_type"] for t in tasks], ["pant_long", "top_long"])

            with chdir(workspace):
                test_bridge.DemosAndTrialTest().serve(body, budget=1, episodes=3, work_dir=work,
                                                      verified_snapshots=Path(tmp, "verified"))
