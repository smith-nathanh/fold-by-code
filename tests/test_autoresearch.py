import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from foldkit.autoresearch import (
    actor_failure,
    TSV_COLUMNS,
    append_tsv,
    extract_round_cost,
    load_train_split,
    meets_target,
    pick_next_target,
    should_keep,
)
from foldkit.eval_suite import (
    group_tasks_by_garment,
    load_suite,
    render_dev_report,
    summarize_suite,
)


class EvalSuiteTest(unittest.TestCase):
    def test_load_and_group_suite(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "dev.json")
            path.write_text(json.dumps({
                "name": "dev-v1",
                "tasks": [
                    {"garment": "Pant_Short_Seen_5", "kind": "pant_short", "seed": 1000},
                    {"garment": "Pant_Long_Seen_5", "kind": "pant_long", "seed": 1000},
                    {"garment": "Pant_Short_Seen_5", "kind": "pant_short", "seed": 1001},
                ],
            }))
            name, tasks = load_suite(path)
        self.assertEqual(name, "dev-v1")
        self.assertTrue(all(t["reseed_garment_rng"] for t in tasks))
        groups = group_tasks_by_garment(tasks)
        self.assertEqual([g[0] for g in groups], [
            ("Pant_Short_Seen_5", "pant_short"),
            ("Pant_Long_Seen_5", "pant_long"),
        ])
        self.assertEqual([t["seed"] for t in groups[0][1]], [1000, 1001])

    def test_summarize_and_sanitized_dev_report(self):
        episodes = [
            {"garment": "Pant_Short_Seen_5", "kind": "pant_short", "seed": 1000,
             "reason": "success", "steps": 179, "returncode": 0, "stdout": "ok", "stderr": ""},
            {"garment": "Pant_Short_Seen_5", "kind": "pant_short", "seed": 1001,
             "reason": "not_folded", "steps": 254, "returncode": 0,
             "stdout": "lift {'left': 400, 'right': 300}\ncarried {'left': 0, 'right': 1}", "stderr": ""},
            {"garment": "Top_Long_Unseen_0", "kind": "top_long", "seed": 9001,
             "reason": "simulator_unstable", "steps": 90, "returncode": 1,
             "stdout": "", "stderr": "ValueError: no reachable pick"},
        ]
        summary = summarize_suite(episodes, "work.fold", "dev")
        self.assertEqual((summary["folded"], summary["total"], summary["unstable"], summary["errors"]),
                         (1, 3, 1, 1))
        self.assertAlmostEqual(summary["by_category"]["pant_short"]["rate"], 0.5)
        self.assertEqual(summary["by_category"]["pant_short"]["median_steps"], 179.0)
        report = render_dev_report(summary, failed_lessons="- Round 1 DISCARDED: bad roll")
        self.assertIn("`pant_short` | 1/2 | 50.0%", report)
        self.assertIn("`top_long` | 0/1 | 0.0%", report)
        self.assertIn("ValueError: no reachable pick", report)
        self.assertIn("Round 1 DISCARDED", report)
        # Must never leak garment filenames or seeds into the Researcher report.
        self.assertNotIn("Pant_Short_Seen_5", report)
        self.assertNotIn("Top_Long_Unseen_0", report)
        self.assertNotIn("1001", report)
        self.assertNotIn("9001", report)


class AutoresearchLogicTest(unittest.TestCase):
    def _summary(self, ps, pl, med=200.0, unstable=0):
        total = 16
        folded = ps + pl
        return {
            "folded": folded, "total": total, "rate": folded / total,
            "median_steps_folded": med, "unstable": unstable,
            "by_category": {
                "pant_short": {"folded": ps, "total": 8, "rate": ps / 8},
                "pant_long": {"folded": pl, "total": 8, "rate": pl / 8},
            },
        }

    def test_should_keep_and_regression_guard(self):
        champ = self._summary(6, 2, med=220.0)
        # Strictly more folds, no regression -> KEEP.
        self.assertTrue(should_keep(self._summary(6, 4), champ)[0])
        # More total folds, but drops pant_short by 2 (> max_category_drop=1) -> DISCARD.
        keep, reason = should_keep(self._summary(4, 6), champ, max_category_drop=1)
        self.assertFalse(keep)
        self.assertIn("regression in pant_short", reason)
        # Tied folds, faster median steps, same instability -> KEEP.
        self.assertTrue(should_keep(self._summary(6, 2, med=180.0), champ)[0])
        # Tied folds, faster steps, MORE instability -> DISCARD.
        self.assertFalse(should_keep(self._summary(6, 2, med=180.0, unstable=1), champ)[0])
        # Fewer folds -> DISCARD.
        self.assertFalse(should_keep(self._summary(5, 2), champ)[0])

    def test_pick_next_target_and_meets_target(self):
        train = {
            "pant_short": ["Pant_Short_Seen_0", "Pant_Short_Seen_1"],
            "pant_long": ["Pant_Long_Seen_0", "Pant_Long_Seen_1"],
        }
        dev = self._summary(6, 2)
        t1 = pick_next_target(train, dev, round_idx=1, num_seeds=8)
        t2 = pick_next_target(train, dev, round_idx=2, num_seeds=8)
        t_skip = pick_next_target(train, dev, round_idx=2, num_seeds=8, skip_categories={"pant_long"})
        self.assertEqual((t1["kind"], t1["garment"]), ("pant_long", "Pant_Long_Seen_0"))
        self.assertEqual((t2["kind"], t2["garment"]), ("pant_long", "Pant_Long_Seen_1"))
        self.assertEqual((t_skip["kind"], t_skip["garment"]), ("pant_short", "Pant_Short_Seen_1"))
        self.assertTrue(set(t1["seeds"]).isdisjoint(t2["seeds"]))
        self.assertFalse(meets_target(self._summary(8, 8), target_rate=None, min_category_rate=0.625))
        self.assertFalse(meets_target(self._summary(8, 4), target_rate=0.75, min_category_rate=0.625))
        self.assertTrue(meets_target(self._summary(7, 6), target_rate=0.75, min_category_rate=0.625))

    def test_frozen_splits_are_disjoint_and_complete(self):
        splits_dir = Path(__file__).resolve().parents[1] / "splits"
        train = load_train_split(splits_dir / "train.json")
        _, dev_tasks = load_suite(splits_dir / "dev.json")
        _, test_tasks = load_suite(splits_dir / "test.json")
        train_set = {g for gs in train.values() for g in gs}
        dev_set = {t["garment"] for t in dev_tasks}
        test_set = {t["garment"] for t in test_tasks}
        self.assertEqual((len(train_set), len(dev_set), len(test_set)), (20, 8, 20))
        self.assertEqual((len(dev_tasks), len(test_tasks)), (32, 200))
        self.assertFalse(train_set & dev_set)
        self.assertFalse(train_set & test_set)
        self.assertFalse(dev_set & test_set)
        self.assertEqual(len(group_tasks_by_garment(dev_tasks)), 8)
        self.assertEqual(len(group_tasks_by_garment(test_tasks)), 20)

    def test_tsv_train_split_and_cost_extraction(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            split = root / "train.json"
            split.write_text(json.dumps({"garments": {"pant_short": ["Pant_Short_Seen_0"]}}))
            self.assertEqual(load_train_split(split), {"pant_short": ["Pant_Short_Seen_0"]})
            (root / "agent-result.json").write_text(json.dumps({"usage": {"total_cost_usd": 3.3}}))
            (root / "consolidation-result.json").write_text(json.dumps({"usage": {"total_cost_usd": 0.74}}))
            self.assertAlmostEqual(extract_round_cost(root), 4.04)
            tsv = root / "results.tsv"
            append_tsv(tsv, {"round": 0, "decision": "BASELINE", "dev_folded": 4, "dev_total": 32})
            lines = tsv.read_text().splitlines()
            self.assertEqual(lines[0].split("\t"), list(TSV_COLUMNS))
            self.assertEqual(lines[1].split("\t")[0], "0")
            self.assertEqual(lines[1].split("\t")[-2], "BASELINE")

class ActorFailureTest(unittest.TestCase):
    def _result(self, root, **fields):
        Path(root, "agent-result.json").write_text(json.dumps(fields))
        return actor_failure(Path(root))

    def test_normal_and_capped_sessions_are_scored(self):
        with TemporaryDirectory() as tmp:
            self.assertIsNone(self._result(tmp, status="completed", usage={"total_input_tokens": 9}, text="done"))
            self.assertIsNone(self._result(tmp, status="timeout", usage={}, text=""))
            # An error after real work with no provider cause keeps the old behaviour.
            self.assertIsNone(self._result(
                tmp, status="error(error_max_turns)", usage={"total_input_tokens": 5, "num_turns": 3}, text="ran out"))

    def test_billing_errors_and_empty_sessions_abort_the_round(self):
        from foldkit.harnesses import fatal_provider_error, recover_rho_session
        billing = "You have no credits remaining. Add credits to continue using the API."
        self.assertIsNotNone(fatal_provider_error("error", billing))
        self.assertIsNone(fatal_provider_error("completed", "folded three of four categories"))
        with TemporaryDirectory() as tmp:
            self.assertIn("no agent-result", actor_failure(Path(tmp)))
            self.assertIn("fatal provider", self._result(tmp, status="error", usage={}, text="", fatal_error=billing))
            self.assertIn("fatal provider", self._result(
                tmp, status="error", usage={"total_input_tokens": 11988414, "total_cost_usd": 8.35}, text=billing))
            # Shape rho-agent wrote before usage recovery: error, nothing recorded.
            self.assertIn("no recorded model usage", self._result(tmp, status="error", usage={}, text=""))

            session = Path(tmp, "67221f27")
            session.mkdir()
            (session / "meta.json").write_text(json.dumps(
                {"status": "error", "input_tokens": 100, "output_tokens": 7, "cost_usd": 8.3528}))
            (session / "trace.jsonl").write_text(
                json.dumps({"type": "llm_end", "cost_usd": 0.1}) + "\n"
                + json.dumps({"type": "llm_error", "kind": "transient", "error": billing}) + "\n"
                + "not json \"llm_error\"\n")
            usage, error = recover_rho_session(session)
            self.assertEqual(usage["total_input_tokens"], 100)
            self.assertAlmostEqual(usage["total_cost_usd"], 8.3528)
            self.assertEqual(error, billing)
            self.assertEqual(recover_rho_session(Path(tmp, "missing")), ({}, ""))
