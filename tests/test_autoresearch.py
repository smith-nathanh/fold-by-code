import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from foldkit.autoresearch import (
    actor_failure,
    TSV_COLUMNS,
    append_tsv,
    extract_round_cost,
    only_split,
    render_history,
)
from foldkit.eval_suite import (
    group_tasks_by_garment,
    load_suite,
    render_dev_output,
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
        report = render_dev_report(summary)
        self.assertIn("`pant_short` | 1/2 | 50.0%", report)
        self.assertIn("`top_long` | 0/1 | 0.0%", report)
        self.assertIn("ValueError: no reachable pick", report)
        # Must never leak garment filenames or seeds into the Researcher report.
        self.assertNotIn("Pant_Short_Seen_5", report)
        self.assertNotIn("Top_Long_Unseen_0", report)
        self.assertNotIn("1001", report)
        self.assertNotIn("9001", report)
        output = render_dev_output(summary)
        self.assertIn("lift {'left': 400, 'right': 300}\ncarried {'left': 0, 'right': 1}", output)
        self.assertIn("`pant_short` trial 1 that folded", output)
        self.assertIn("ValueError: no reachable pick", output)
        for leak in ("Pant_Short_Seen_5", "Top_Long_Unseen_0", "1001", "9001"):
            self.assertNotIn(leak, output)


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

    def test_history_tells_the_agent_what_his_changes_did(self):
        self.assertEqual(render_history([]), "")
        history = [{"round": 0, "commit": "aaa1111", "only": None, "summary": self._summary(6, 2)},
                   {"round": 1, "commit": "bbb2222", "only": None, "summary": self._summary(8, 3)},
                   {"round": 2, "commit": "ccc3333", "only": "pant_long", "summary": self._summary(5, 4)}]
        text = render_history(history)
        self.assertIn("| 0 | starting library | `aaa1111` | 8/16 | 6/8 | 2/8 |", text)
        self.assertIn("| 2 | `pant_long` only | `ccc3333` | 9/16 | 5/8 | 4/8 |", text)
        self.assertIn("The library in `work/` now is round 2's (commit `ccc3333`).", text)
        self.assertNotIn("round before", text)

    def test_only_split_keeps_one_category(self):
        split = {"name": "train", "garments": {"pant_short": ["A"], "pant_long": ["B", "C"]}}
        self.assertEqual(only_split(split, "pant_long")["garments"], {"pant_long": ["B", "C"]})
        with self.assertRaises(ValueError):
            only_split(split, "top_long")

    def test_frozen_splits_are_disjoint_and_complete(self):
        splits_dir = Path(__file__).resolve().parents[1] / "splits"
        train = json.loads((splits_dir / "train.json").read_text())["garments"]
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
            (root / "agent-result.json").write_text(json.dumps({"usage": {"total_cost_usd": 3.3}}))
            (root / "consolidation-result.json").write_text(json.dumps({"usage": {"total_cost_usd": 0.74}}))
            self.assertAlmostEqual(extract_round_cost(root), 4.04)
            tsv = root / "results.tsv"
            append_tsv(tsv, {"round": 0, "decision": "BASELINE", "dev_folded": 4, "dev_total": 32})
            lines = tsv.read_text().splitlines()
            self.assertEqual(lines[0].split("\t"), list(TSV_COLUMNS))
            self.assertEqual(lines[1].split("\t")[0], "0")
            self.assertEqual(lines[1].split("\t")[-2], "BASELINE")

class HandoverProblemsTest(unittest.TestCase):
    def test_failed_checks_and_feedback_leak(self):
        from foldkit.autoresearch import handover_problems
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.assertEqual(handover_problems(folder), ([], None))
            checks = [{"cmd": "python -c import work.fold", "returncode": 0, "tail": ""},
                      {"cmd": "(scan) control code must not read practice-only fold_checks",
                       "returncode": 0, "tail": "none"},
                      {"cmd": "python -m work.test_offline", "returncode": 1,
                       "tail": "Traceback\nAssertionError: classified top_long as pant_long"}]
            (folder / "finalize-result.json").write_text(json.dumps({"checks": checks}))
            failed, leak = handover_problems(folder)
            self.assertIsNone(leak)
            self.assertEqual(len(failed), 1)
            self.assertIn("work.test_offline", failed[0])
            self.assertIn("classified top_long as pant_long", failed[0])
            checks[1].update(returncode=1, tail="found in: fold.py, trousers.py")
            (folder / "finalize-result.json").write_text(json.dumps({"checks": checks}))
            failed, leak = handover_problems(folder)
            self.assertEqual((len(failed), leak), (1, "found in: fold.py, trousers.py"))
            for check in checks:
                check["stale"] = check["cmd"].startswith("python")
            (folder / "finalize-result.json").write_text(json.dumps({"checks": checks, "errors": ["commit: boom"]}))
            failed, leak = handover_problems(folder)
            self.assertEqual(leak, "found in: fold.py, trousers.py")
            self.assertEqual(len(failed), 2)
            self.assertIn("commit: boom", failed[0])
            self.assertIn("work guard put back", failed[1])
            for check in checks:
                check.pop("stale")
            checks[2].update(returncode=None, tail="timed out after 300s")
            (folder / "finalize-result.json").write_text(json.dumps({"checks": checks}))
            self.assertIn("timed out", handover_problems(folder)[0][0])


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


class LoopTest(unittest.TestCase):
    """scripts/autoresearch.py end to end, with the cloud job replaced by a local fake."""

    def run_loop(self, tmp, *extra, env=None, check=True):
        import os
        import subprocess
        import sys
        repo = Path(__file__).resolve().parents[1]
        (tmp / "results").mkdir(exist_ok=True)
        full_env = dict(os.environ, LAUNDRY_LOCAL_RESULTS=str(tmp / "results"), FAKE_LOG=str(tmp / "calls.log"),
                        FAKE_FOLDS="8,12,4", **(env or {}))
        proc = subprocess.run(
            [sys.executable, str(repo / "scripts/autoresearch.py"), "--run-dir", str(tmp / "run"),
             "--train-split", str(repo / "splits/train.json"), "--dev-split", str(repo / "splits/dev.json"),
             "--sky-python", str(repo / "tests/fixtures/fake_submit.py"), *extra],
            capture_output=True, text=True, env=full_env)
        if check:
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        return proc

    def calls(self, tmp):
        return [json.loads(line) for line in (tmp / "calls.log").read_text().splitlines()]

    def test_rounds_continue_from_the_latest_work_and_report_every_score(self):
        with TemporaryDirectory() as raw:
            tmp = Path(raw)
            self.run_loop(tmp, "--max-rounds", "3", "--only", "pant_long", "--note", "Replay a demo first.")
            state = json.loads((tmp / "run/state.json").read_text())
            self.assertEqual((state["completed_rounds"], state["total_cost_usd"]), (3, 7.5))
            self.assertEqual([h["only"] for h in state["history"]], ["pant_long"] * 3)
            practice = [c for c in self.calls(tmp) if "--eval-suite" not in c]
            self.assertNotIn("--prior-work", practice[0])
            for later in practice[1:]:
                self.assertEqual(later[later.index("--prior-work") + 1], str((tmp / "run/current").resolve()))
            split = json.loads(Path(practice[0][practice[0].index("--train-split") + 1]).read_text())
            self.assertEqual(list(split["garments"]), ["pant_long"])
            report = (tmp / "run/round-03-dev-report.md").read_text()
            self.assertTrue(report.startswith("## Note from the operator\n\nReplay a demo first.\n"))
            self.assertIn("| 1 | `pant_long` only |", report)
            self.assertIn("| 8/32 |", report)
            self.assertIn("| 12/32 |", report)
            self.assertNotIn("| 4/32 |", report)  # round 3's own score comes after its report
            self.assertEqual((tmp / "run/current/fold.py").read_text(),
                             Path(state["history"][-1]["work"], "fold.py").read_text())
            rows = (tmp / "run/results.tsv").read_text().splitlines()
            self.assertEqual(len(rows), 4)

    def test_local_quota_checkpoint_preserves_budget_and_separates_dev(self):
        with TemporaryDirectory() as raw:
            tmp = Path(raw)
            args = ["--max-rounds", "1", "--harness", "codex-local", "--episodes", "48"]
            failed = self.run_loop(tmp, *args, env={"FAKE_FATAL": "1"}, check=False)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("paused before Dev", failed.stderr)
            state = json.loads((tmp/"run/state.json").read_text())
            self.assertEqual(state["local_episodes_used"], 1)
            blocked = self.run_loop(tmp, *args, "--train-budget", "1200", check=False)
            self.assertIn("original --train-budget", blocked.stderr)
            self.assertEqual(len(self.calls(tmp)), 1)
            self.run_loop(tmp, *args)
            start, resume, dev = self.calls(tmp)
            self.assertNotIn("--prior-work", start)
            self.assertNotIn("--max-cost", start)
            self.assertEqual(start[start.index("--local-seconds")+1], "8520")
            self.assertEqual(resume[resume.index("--local-seconds")+1], "8395")
            self.assertNotIn("--local-smoke", resume)
            self.assertNotIn("--local-seconds", dev)
            self.assertEqual(resume[resume.index("--episodes")+1], "47")
            self.assertEqual(resume[resume.index("--seed-base")+1], "101")
            self.assertEqual(resume[resume.index("--prior-work")+1], state["local_checkpoint"]+"/work")
            self.assertIn("--experience", resume)
            self.assertIn("--eval-suite", dev)
            self.assertNotIn("--experience", dev)
            state = json.loads((tmp/"run/state.json").read_text())
            self.assertEqual(state["completed_rounds"], 1)
            self.assertEqual(len(state["local_runs"]), 2)
            self.assertNotIn("local_checkpoint", state)
            usage = json.loads((tmp/"run/round-01-train.json").read_text())
            self.assertEqual(usage, state["history"][0]["train"])
            self.assertEqual((usage["research_seconds"], usage["research_seconds_left"]), (250, 8270))
            self.assertEqual((usage["physical_attempts"], usage["unique_placements"]), (2, 1))

    def test_separate_train_dev_budgets_and_legacy_alias(self):
        for option, dev_budget in [("--train-budget", ["--dev-budget", "500"]), ("--budget", [])]:
            with self.subTest(option=option), TemporaryDirectory() as raw:
                tmp = Path(raw)
                self.run_loop(tmp, "--max-rounds", "1", option, "900", *dev_budget)
                train, dev = self.calls(tmp)
                self.assertEqual(train[train.index("--budget")+1], "900")
                self.assertEqual(dev[dev.index("--budget")+1], "500" if dev_budget else "600")
                state = json.loads((tmp/"run/state.json").read_text())
                self.assertEqual(state["history"][0]["train"]["action_budget"], 900)

    def test_local_exhaustion_prevents_more_practice_but_allows_pending_dev(self):
        args = ["--max-rounds", "1", "--harness", "codex-local"]
        with TemporaryDirectory() as raw:
            tmp = Path(raw)
            self.run_loop(tmp, *args, env={"FAKE_FATAL": "1", "FAKE_SECONDS": "8520"}, check=False)
            blocked = self.run_loop(tmp, *args, check=False)
            self.assertIn("No researcher time remains", blocked.stderr)
            self.assertEqual(len(self.calls(tmp)), 1)
        with TemporaryDirectory() as raw:
            tmp = Path(raw)
            self.run_loop(tmp, *args, env={"FAKE_FAIL_EVAL": "1", "FAKE_SECONDS": "8520"}, check=False)
            blocked = self.run_loop(tmp, *args, "--dev-budget", "1200", check=False)
            self.assertIn("original --dev-budget", blocked.stderr)
            self.run_loop(tmp, *args, "--max-rounds", "2")
            start, failed_dev, retried_dev, new_round, _ = self.calls(tmp)
            self.assertEqual(failed_dev, retried_dev)
            for call in (start, new_round):
                self.assertEqual(call[call.index("--local-seconds")+1], "8520")

    def test_local_interruption_before_ledger_update(self):
        with TemporaryDirectory() as raw:
            tmp = Path(raw)
            args = ["--max-rounds", "1", "--harness", "codex-local"]
            self.run_loop(tmp, *args, env={"FAKE_FATAL": "1"}, check=False)
            # Simulate the parent being killed while the submitter finished.
            state = tmp / "run/state.json"
            state.write_text(json.dumps(dict(history=[], completed_rounds=0, started=True, total_cost_usd=0)))
            recovered = self.run_loop(tmp, *args, check=False)
            self.assertIn("Recovering previously submitted practice", recovered.stdout)
            self.assertEqual(len(self.calls(tmp)), 1)
            receipt = tmp / "run/round-01-attempt-02-time.json"
            receipt.write_text(json.dumps(dict(research_seconds=None, results=str(tmp/"incomplete"))))
            blocked = self.run_loop(tmp, *args, check=False)
            self.assertIn("Unresolved local session", blocked.stderr)
            self.assertEqual(len(self.calls(tmp)), 1)

    def test_archives_sent_only_to_practice(self):
        with TemporaryDirectory() as raw:
            tmp = Path(raw)
            self.run_loop(tmp, "--max-rounds", "1")
            history = json.loads((tmp / "run/state.json").read_text())["history"]
            archive = Path(history[0]["work"]).parent / "experience"
            archive.mkdir()
            self.run_loop(tmp, "--max-rounds", "2")
            practice, dev = self.calls(tmp)[-2:]
            self.assertEqual(practice[practice.index("--experience")+1], str(archive))
            self.assertNotIn("--experience", dev)

    def test_interrupted_dev_eval_resumes_without_repeating_practice(self):
        with TemporaryDirectory() as raw:
            tmp = Path(raw)
            failed = self.run_loop(tmp, "--max-rounds", "1", env={"FAKE_FAIL_EVAL": "1"}, check=False)
            self.assertNotEqual(failed.returncode, 0)
            state = json.loads((tmp / "run/state.json").read_text())
            self.assertEqual((state["completed_rounds"], state["total_cost_usd"]), (0, 2.5))
            self.assertEqual(state["pending_eval"]["round"], 1)
            # The saved practice used the entire model cap. Its Dev retry is model-free.
            self.run_loop(tmp, "--max-rounds", "2", "--max-total-cost", "2.50")
            state = json.loads((tmp / "run/state.json").read_text())
            self.assertEqual((state["completed_rounds"], state["total_cost_usd"]), (1, 2.5))
            self.assertEqual(len([c for c in self.calls(tmp) if "--eval-suite" not in c]), 1)

    def test_simulator_interruption_survives_scoring_and_reaches_next_round(self):
        with TemporaryDirectory() as raw:
            tmp = Path(raw)
            proc = self.run_loop(tmp, "--max-rounds", "2", env={"FAKE_RESET_STALL": "1"})
            note = "The simulator stopped during episode 20 (simulator_reset_stall_120s)."
            self.assertIn(note, proc.stdout)
            state_file = tmp / "run/state.json"
            state = json.loads(state_file.read_text())
            self.assertEqual((state["completed_rounds"], state["total_cost_usd"]), (1, 2.5))
            self.assertIn("Stopping before the next paid practice round", proc.stdout)
            self.assertIn(note, (tmp / "run/results.tsv").read_text())
            self.assertEqual(state["history"][0].pop("practice_interruption"), note)
            # Older saved runs, such as E010 round five, only have the simulator log.
            state_file.write_text(json.dumps(state))
            self.run_loop(tmp, "--max-rounds", "2")
            self.assertIn("Round 1 practice was interrupted. " + note,
                          (tmp / "run/round-02-dev-report.md").read_text())

    def test_cut_off_session_records_spend_and_is_not_scored(self):
        with TemporaryDirectory() as raw:
            tmp = Path(raw)
            proc = self.run_loop(tmp, "--max-rounds", "1", env={"FAKE_FATAL": "1"}, check=False)
            self.assertIn("aborted before Dev eval", proc.stderr)
            state = json.loads((tmp / "run/state.json").read_text())
            self.assertEqual((state["completed_rounds"], state["total_cost_usd"]), (0, 2.5))
            self.assertFalse([c for c in self.calls(tmp) if "--eval-suite" in c])

    def test_failed_job_with_a_fetched_result_still_counts(self):
        with TemporaryDirectory() as raw:
            tmp = Path(raw)
            self.run_loop(tmp, "--max-rounds", "1", env={"FAKE_JOB_FAILS": "1"})
            state = json.loads((tmp / "run/state.json").read_text())
            self.assertEqual((state["completed_rounds"], state["total_cost_usd"]), (1, 2.5))

    def test_start_from_a_library_dry_run_and_old_run_folder(self):
        import subprocess
        with TemporaryDirectory() as raw:
            tmp = Path(raw)
            start = tmp / "start"
            start.mkdir()
            subprocess.run(["git", "init", "-q", str(start)], check=True)
            (start / "fold.py").write_text("ROUND = 'start'\n")
            subprocess.run(["git", "-C", str(start), "-c", "user.name=t", "-c", "user.email=t@t",
                            "add", "-A"], check=True)
            subprocess.run(["git", "-C", str(start), "-c", "user.name=t", "-c", "user.email=t@t",
                            "commit", "-qm", "start"], check=True)
            summary = tmp / "start-summary.json"
            summary.write_text(json.dumps({"suite": "dev", "module": "work.fold", "folded": 22, "total": 32,
                                           "rate": 0.6875, "median_steps_folded": 299, "unstable": 0,
                                           "errors": 0, "episodes": [], "by_category": {}}))
            begin = ("--initial-work", str(start), "--initial-summary", str(summary))
            self.run_loop(tmp, *begin, "--max-rounds", "1", "--dry-run")
            self.assertFalse((tmp / "run").exists())
            self.run_loop(tmp, *begin, "--max-rounds", "1")
            state = json.loads((tmp / "run/state.json").read_text())
            self.assertEqual(Path(state["history"][0]["work"]).name, "round-00-work")
            self.assertEqual(Path(state["history"][0]["work"], "fold.py").read_text(), "ROUND = 'start'\n")
            self.assertNotEqual((tmp / "run/current/fold.py").read_text(), "ROUND = 'start'\n")
            self.assertEqual(len([c for c in self.calls(tmp) if "--eval-suite" in c]), 1)
            (tmp / "old").mkdir()
            (tmp / "old/state.json").write_text(json.dumps({"completed_rounds": 2, "plateau": 1}))
            import os
            import sys
            repo = Path(__file__).resolve().parents[1]
            old = subprocess.run(
                [sys.executable, str(repo / "scripts/autoresearch.py"), "--run-dir", str(tmp / "old"),
                 "--train-split", str(repo / "splits/train.json"), "--dev-split", str(repo / "splits/dev.json")],
                capture_output=True, text=True, env=dict(os.environ))
            self.assertIn("use a new --run-dir", old.stderr)


class RecheckAfterGuardTest(unittest.TestCase):
    def test_scan_is_repeated_and_executed_checks_marked_stale(self):
        from foldkit.finalize import SCAN, recheck_after_guard
        with TemporaryDirectory() as raw:
            tmp = Path(raw)
            work = tmp / "work"
            work.mkdir()
            (work / "fold.py").write_text("obs.get('fold_checks')\n")  # what the guard put back
            result, guard = tmp / "finalize-result.json", tmp / "work-guard.json"
            result.write_text(json.dumps({"checks": [
                {"cmd": "python -c import work.fold", "returncode": 0, "tail": ""},
                {"cmd": SCAN, "returncode": 0, "tail": "none"}]}))
            guard.write_text(json.dumps({"reverted": True}))
            report = recheck_after_guard(work, result, guard)
            self.assertEqual([(c["cmd"] == SCAN, c["returncode"], c.get("stale", False)) for c in report["checks"]],
                             [(False, 0, True), (True, 1, False)])
            self.assertEqual(json.loads(result.read_text())["guard_reverted"], True)
            guard.write_text(json.dumps({"reverted": False}))
            (work / "fold.py").write_text("pass\n")
            report = recheck_after_guard(work, result, guard)
            self.assertEqual([c["returncode"] for c in report["checks"]], [0, 0])
            self.assertTrue(report["checks"][0]["stale"])  # a flag once set is kept
