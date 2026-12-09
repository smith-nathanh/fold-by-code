from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from foldkit import eval_suite


def task(seed):
    return {"garment": f"garment-{seed // 3}", "kind": "pant_long", "seed": seed}


class EvalRecoveryTest(unittest.TestCase):
    def run_suite(self, directory, grouped, runner):
        manifest = directory / "dev.json"
        manifest.write_text(json.dumps([task(seed) for seed in range(6)]))
        argv = ["eval_suite", "--suite", str(manifest), "--module", "work.fold",
                "--workspace", str(directory), "--actor-python", sys.executable,
                "--output", str(directory), "--max-restarts", "1"]
        if grouped:
            argv.append("--restart-per-garment")
        with patch.object(sys, "argv", argv), patch.object(eval_suite, "run_task_batch", runner), \
                redirect_stdout(io.StringIO()):
            eval_suite.main()

    def test_independent_interruptions_keep_the_same_starts_and_all_outcomes(self):
        for grouped in (False, True):
            with self.subTest(grouped=grouped), TemporaryDirectory() as tmp:
                directory = Path(tmp)
                interrupted = set()
                attempts = []

                def simulator(tasks, on_episode, out_dir, **kwargs):
                    self.assertNotIn(out_dir, attempts)
                    attempts.append(out_dir)
                    completed = []
                    for spec in tasks:
                        seed = spec["seed"]
                        if seed not in interrupted:
                            interrupted.add(seed)
                            return completed, True
                        reason = "simulator_unstable" if seed == 1 else "success"
                        rec = dict(spec, reason=reason, steps=40)
                        completed.append(rec)
                        on_episode(rec)
                    return completed, False

                self.run_suite(directory, grouped, simulator)
                summary = json.loads((directory / "suite-summary.json").read_text())
                self.assertEqual((summary["folded"], summary["total"], summary["unstable"]), (5, 6, 1))
                self.assertEqual([e["seed"] for e in summary["episodes"]], list(range(6)))
                self.assertFalse((directory / "suite-progress.json").exists())
                self.assertTrue((directory / "dev-report.md").exists())

    def test_unavailable_start_leaves_partial_diagnostics_and_no_score(self):
        for grouped in (False, True):
            with self.subTest(grouped=grouped), TemporaryDirectory() as tmp:
                directory = Path(tmp)
                attempts = []

                def simulator(tasks, on_episode, **kwargs):
                    attempts.append(tasks[0]["seed"])
                    if tasks[0]["seed"] != 0:
                        return [], True
                    rec = dict(tasks[0], reason="budget", steps=600)
                    on_episode(rec)
                    return [rec], True

                with self.assertRaisesRegex(SystemExit, r"incomplete \(1/6\).*seed=1"):
                    self.run_suite(directory, grouped, simulator)
                self.assertEqual(attempts, [0, 1])
                progress = json.loads((directory / "suite-progress.json").read_text())
                self.assertEqual((progress["status"], progress["total"], progress["scheduled"]),
                                 ("incomplete", 1, 6))
                self.assertIn("seed=1", progress["error"])
                self.assertEqual([e["reason"] for e in progress["episodes"]], ["budget"])
                self.assertFalse((directory / "suite-summary.json").exists())
                self.assertFalse((directory / "dev-report.md").exists())

    def test_batch_excludes_crash_and_stale_reset_but_keeps_completed_policy_outcome(self):
        for exit_during_policy in (True, False):
            with self.subTest(exit_during_policy=exit_during_policy), TemporaryDirectory() as tmp, \
                    patch.object(eval_suite, "Robot") as robot, patch.object(eval_suite, "server_for"), \
                    patch.object(eval_suite.subprocess, "Popen"), \
                    patch.object(eval_suite, "_run_module_cmd", return_value=(0, "", "", None)), \
                    redirect_stdout(io.StringIO()):
                observations = [{"episode": 0}, {"done": True, "reason": "simulator_unstable", "targets_issued": 20}]
                if exit_during_policy:
                    robot.return_value.reset.return_value = {"episode": 1}
                    observations.append({"done": True, "reason": "simulator_exited_1", "targets_issued": 7})
                else:
                    robot.return_value.reset.return_value = {"episode": 0, "done": True, "reason": "success"}
                robot.return_value.observe.side_effect = observations
                records, interrupted = eval_suite.run_task_batch(
                    [task(0), task(1)], module="work.fold", budget=600, out_dir=Path(tmp),
                    actor_python=Path(sys.executable), workspace=Path(tmp),
                )
                self.assertTrue(interrupted)
                self.assertEqual([(r["seed"], r["reason"]) for r in records], [(0, "simulator_unstable")])

    def test_success_on_current_start_needs_no_policy_action(self):
        with TemporaryDirectory() as tmp, patch.object(eval_suite, "Robot") as robot, \
                patch.object(eval_suite, "server_for"), patch.object(eval_suite.subprocess, "Popen"), \
                patch.object(eval_suite, "_run_module_cmd") as policy, redirect_stdout(io.StringIO()):
            robot.return_value.observe.return_value = {
                "episode": 0, "done": True, "reason": "success", "targets_issued": 0,
            }
            records, interrupted = eval_suite.run_task_batch(
                [task(0)], module="work.fold", budget=600, out_dir=Path(tmp),
                actor_python=Path(sys.executable), workspace=Path(tmp),
            )
            policy.assert_not_called()
            self.assertFalse(interrupted)
            self.assertEqual([(r["reason"], r["steps"]) for r in records], [("success", 0)])

    def test_completed_output_is_preserved_on_an_accidental_rerun(self):
        with TemporaryDirectory() as tmp, redirect_stderr(io.StringIO()):
            directory = Path(tmp)
            previous = directory / "suite-summary.json"
            previous.write_text('{"existing": true}')
            with self.assertRaises(SystemExit):
                self.run_suite(directory, False, None)
            self.assertEqual(previous.read_text(), '{"existing": true}')
            self.assertFalse((directory / "suite-progress.json").exists())
