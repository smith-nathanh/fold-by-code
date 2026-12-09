from contextlib import chdir
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from foldkit.coverage import policy_coverage
from foldkit.revisions import revision_control_digest
from tests import test_bridge


class PolicyCoverageTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.workspace = Path(tmp.name, "actor")
        prepare = Path(__file__).resolve().parents[1] / "scripts/prepare-actor.sh"
        subprocess.run(["bash", str(prepare), str(self.workspace)], check=True)
        self.work = self.workspace / "work"
        source = ("from foldkit import Robot\nr = Robot()\nobs = r.observe()\n"
                  "r.submit(obs['frame'], [obs['joints']])\n")
        self.first = self.commit("fold.py", source)
        self.second = self.commit("fold.py", source + "print('revised')\n")

    def commit(self, name, content):
        (self.work / name).write_text(content)
        subprocess.run(["git", "add", name], cwd=self.work, check=True)
        subprocess.run(["git", "commit", "-qm", name], cwd=self.work, check=True)
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.work, text=True).strip()

    def test_multi_garment_comparison_and_coverage_use_entire_executables(self):
        def body(robot, tasks):
            robot.observe()
            selected = [("pant_long", 0), ("top_long", 0)]
            with self.assertRaisesRegex(ValueError, "available"):
                list(robot.compare(self.first, self.second, garments=selected, pairs=2, fresh=1))
            self.assertEqual(len(tasks), 1)
            rows = list(robot.compare(self.first, self.second, garments=selected, pairs=1, fresh=1))
            self.assertEqual([r["role"] for r in rows], ["baseline", "candidate", "fresh"] * 2)
            self.assertEqual([r["practice_category"] for r in rows], ["pant_long"] * 3 + ["top_long"] * 3)
            self.assertTrue(all(r["control_code_changed"] for r in rows))
            report = robot.coverage(self.first, self.second)
            for kind in ("top_long", "pant_long"):
                self.assertEqual(report["baseline"]["pinned"][kind]["placements"], 1)
                self.assertEqual(report["candidate"]["pinned"][kind], {
                    "garment_count": 1, "garment_indices": [0], "placements": 2, "attempts": 2, "repeat_attempts": 0,
                    "outcomes": {"budget": 2}, "incomplete": {}})
            placements = report["placements"]["pinned"]
            self.assertEqual({p["placement_id"] for p in placements["matched"]},
                             {rows[0]["placement_id"], rows[3]["placement_id"]})
            self.assertEqual(len(placements["candidate_only"]), 2)
            self.assertEqual(placements["baseline_only"], [])
            self.assertEqual(len(tasks), 6)

        with chdir(self.workspace):
            test_bridge.DemosAndTrialTest().serve(body, budget=1, episodes=6, work_dir=self.work,
                                                  verified_snapshots=self.workspace.parent / "verified")

    def test_old_ledgers_and_matching_content_are_distinct_from_pinned_evidence(self):
        notes_commit = self.commit("STATE.md", "practice notes")
        digest = revision_control_digest(self.work, self.second)
        current = dict(episode=2, session_id="unique-session", category="pant_long", garment_index=0,
                       revision=self.second, placement_id="placement-1", control_digest=digest,
                       reason="success", run_kind="policy")
        logs = self.work / "logs" / "session-old"
        logs.mkdir(parents=True)
        (logs / "episodes.tsv").write_text(
            "episode\tcategory\tgarment_index\tstart_index\tdemo\tcode\treason\n"
            + "".join(f"{i}\tpant_long\t0\t{i}\t0\t{digest[:10]}\tbudget\n" for i in range(7)))
        saved = self.work / "logs" / "session-new"
        saved.mkdir()
        (saved / "episodes.tsv").write_text("\t".join(current) + "\n"
                                            + "\t".join(map(str, current.values())) + "\n")
        live = [current, {**current, "episode": 3, "revision": None},
                {**current, "episode": 4, "run_kind": "mixed"}]
        report = policy_coverage(self.work, live, self.second, notes_commit)
        self.assertFalse(report["control_code_changed"])
        self.assertEqual(set(report["placements"]), {"pinned"})
        self.assertEqual(report["candidate"]["pinned"], {})
        self.assertEqual(report["baseline"]["pinned"]["pant_long"]["attempts"], 1)
        self.assertEqual(report["candidate"]["same_python"]["pant_long"]["repeat_attempts"], 1)
        self.assertEqual(report["baseline"]["legacy_last_submit"]["pant_long"], {
            "garment_count": 1, "garment_indices": [0], "placements": 1, "attempts": 7, "repeat_attempts": 6,
            "outcomes": {"budget": 7}, "incomplete": {}})

    def test_pairing_across_sessions_needs_a_stable_garment_identity(self):
        old = revision_control_digest(self.work, self.first)
        new = revision_control_digest(self.work, self.second)
        for session, digest in (("a", old), ("b", new)):
            folder = self.work / "logs" / f"session-{session}"
            folder.mkdir(parents=True)
            (folder / "episodes.tsv").write_text(
                "episode\tcategory\tgarment_index\tdemo\tcode\treason\n"
                f"1\ttop_long\t0\t0\t{digest[:10]}\tsuccess\n")
        record = dict(episode=2, category="top_long", garment_id="known-shirt", placement_id="same-layout",
                      reason="success", run_kind="policy")
        live = [{**record, "session_id": "a", "garment_index": 0, "revision": self.first, "control_digest": old},
                {**record, "session_id": "b", "garment_index": 1, "revision": self.second, "control_digest": new,
                 "run_kind": "partial", "reason": "reset", "steps": 2}]
        report = policy_coverage(self.work, live, self.first, self.second)
        overlap = report["placements"]
        self.assertEqual(overlap["pinned"]["matched"][0]["garment_indices"], [0, 1])
        self.assertEqual(overlap["pinned"]["matched"][0]["candidate_incomplete"], {"reset": 1})
        self.assertEqual(report["candidate"]["pinned"]["top_long"]["outcomes"], {})
        self.assertEqual(report["candidate"]["pinned"]["top_long"]["attempts"], 1)
        self.assertEqual(overlap["legacy_last_submit"]["matched"], [])
