import csv
import io
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from foldkit.bridge import Session
from foldkit.finalize import write_episode_log
from foldkit.revisions import policy_revision
from foldkit.work_guard import control_digest
from tests.test_bridge import observation


class TrainLedgerTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.work = self.root / "work"
        self.work.mkdir()
        (self.work / "fold.py").write_text("VALUE = 1\n")
        self.s = self.session()

    def session(self, demos=None):
        s = Session("shirt-a", "top_short", 55, 4, io.StringIO(), timeout=3, episodes=3,
                    practice_pool={"top_short": ["shirt-a", "shirt-b"]},
                    work_dir=self.work, verified_snapshots=self.root / "verified", demos=demos)
        s.handle("/next_task", {})
        s.frame = {"frame": "at-start"}
        return s

    def bind(self, **options):
        return self.s.handle("/actor/start_trial", {"frame": self.s.frame["frame"], "timeout": 10,
                             "module": "work.fold", **options})["id"]

    def step(self, owner=None):
        self.s.handle("/actor/submit", {"frame": self.s.frame["frame"], "targets": [[0] * 12]},
                      trial_id=owner)
        self.assertEqual(self.s.handle("/infer", observation()), {"actions": [0] * 12})

    def end(self):
        self.s.handle("/update_check_status", {"check_status": [True]})
        return self.s.handle("/actor/history", {})["episodes"][-1]

    def test_keys_identify_actual_placement_across_sessions_replays_and_demos(self):
        pose = [0, 0, 1, 3, 2, 0]
        self.s.handle("/reset", {"garment_info": {"object_initial_pose": {"Garment": pose}}})
        original_key = self.s.placement_id
        demos = {"top_short": {"shirt-a": [
            {"pose": [0.0, -0.0, 1.0, 3.0, 2.0, 0.0], "actions": []}]}}
        other = self.session(demos)
        self.assertNotEqual(self.s.practice_session_id, other.practice_session_id)
        self.assertEqual(self.s.garment_id, other.garment_id)
        other.tasks.append(other._make_practice_task("top_short", 0, demo=0))
        other._apply_task(1)
        self.assertEqual(other.placement_id, original_key)
        other.tasks.append(other._make_practice_task("top_short", 0, demo=0))
        other._apply_task(2)
        self.assertEqual(other.placement_id, original_key)
        other._apply_task(0)
        self.assertNotEqual(other.placement_id, original_key)
        other.handle("/reset", {"garment_info": {"object_initial_pose": {"Garment": pose}}})
        self.assertEqual(other.placement_id, original_key)
        other.tasks.append(other._make_practice_task("top_short", 1))
        other._apply_task(3)
        other.handle("/reset", {"garment_info": {"object_initial_pose": {"Garment": pose}}})
        self.assertNotEqual(other.placement_id, original_key)
        self.assertNotEqual(other.garment_id, self.s.garment_id)

        self.step(self.bind())
        row = self.end()
        self.assertEqual(row["placement_id"], original_key)
        self.assertEqual(self.s.handle("/actor/observe", {})["placement_id"], original_key)
        self.assertNotIn("shirt-a", str(row))
        self.assertNotIn("seed", row)
        self.assertNotIn("pose", row)

    def test_whole_committed_run_verifies_git_content_and_persists_identity(self):
        git = ["git", "-C", str(self.work), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run([*git, "init", "-q"], check=True)
        subprocess.run([*git, "add", "fold.py"], check=True)
        subprocess.run([*git, "commit", "-qm", "first policy"], check=True)
        head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        with policy_revision(self.work, head) as (_, workspace):
            owner = self.bind(checkout=workspace.name, revision=head)
            file = workspace / "work" / "fold.py"
            file.write_text("VALUE = 2\n")
            with self.assertRaisesRegex(ValueError, "could not verify"):
                self.step(owner)
            self.assertEqual(self.s.snapshot_store.load_records(), [])
            file.write_bytes((self.work / "fold.py").read_bytes())
            self.step(owner)
        self.s.handle("/infer", {**observation(), "observation.state": [7] * 12})
        row, = self.s.handle("/actor/history", {})["episodes"]
        self.assertEqual((row["run_kind"], row["reason"], row["revision"]),
                         ("policy", "simulator_unstable", head))
        self.assertEqual(row["control_digest"], control_digest({"fold.py": b"VALUE = 1\n"}))
        dest = self.root / "episodes.tsv"
        write_episode_log([row], dest)
        with dest.open() as stream:
            saved, = csv.DictReader(stream, delimiter="\t")
        for key in ("placement_id", "garment_id", "session_id", "run_kind", "control_digest", "revision"):
            self.assertEqual(saved[key], row[key])

    def test_live_policy_and_interactive_steps_have_distinct_provenance(self):
        self.step(self.bind())
        row = self.end()
        self.assertEqual(row["run_kind"], "policy")
        self.assertIsNone(row["revision"])
        self.assertEqual(row["control_digest"], control_digest({"fold.py": b"VALUE = 1\n"}))
        for name in (None, "work.debug"):
            with self.subTest(module=name):
                self.s = self.session()
                self.step(self.bind(module=name) if name else None)
                self.assertEqual(self.end()["run_kind"], "interactive")

    def test_changed_contents_or_human_assistance_never_count_as_a_policy_trial(self):
        # As in a continued practice session, inherit an already verified policy.
        store = self.s.snapshot_store
        initial = store.record(self.work, episode=-1, step=0)
        owner = self.bind()
        (self.work / "fold.py").write_text("VALUE = 2\n")
        self.step(owner)
        row = self.end()
        self.assertEqual(row["run_kind"], "mixed")
        self.assertIsNone(row["control_digest"])
        self.assertIsNone(row["code"])
        self.assertEqual([record["digest"] for record in store.load_records()], [initial])
        self.assertTrue(store.enforce(self.work, commit=False)["reverted"])
        self.assertEqual((self.work / "fold.py").read_text(), "VALUE = 1\n")

        self.s = self.session()
        owner = self.bind()
        self.step(owner)
        self.s.handle("/actor/end_trial", {}, trial_id=owner)
        self.s.frame = {"frame": "next"}
        self.step()
        self.assertEqual(self.end()["run_kind"], "mixed")

    def test_early_exit_and_legacy_unattributed_trials(self):
        owner = self.bind()
        self.step(owner)
        self.s.handle("/actor/end_trial", {}, trial_id=owner)
        with self.s.changed:
            self.s.finish_episode("reset")
        self.assertEqual(self.s.history[-1]["run_kind"], "partial")

        self.s = self.session()
        self.bind()
        with self.s.changed:
            self.s.finish_episode("reset")
        self.assertEqual(self.s.history[-1]["run_kind"], "partial")

        self.s = self.session()
        # Previous clients did not tell the bridge which module executed.
        self.step(self.s.handle("/actor/start_trial", {"frame": "at-start", "timeout": 10})["id"])
        self.assertEqual(self.end()["run_kind"], "unverified")

    def test_unreadable_launch_snapshot_cannot_certify_later_contents(self):
        with patch("foldkit.bridge.control_files", side_effect=OSError("temporary read failure")):
            owner = self.bind()
        (self.work / "fold.py").write_text("VALUE = 2\n")
        self.step(owner)
        self.assertEqual(self.end()["run_kind"], "unverified")
        self.assertEqual(self.s.snapshot_store.load_records(), [])
