import unittest

from foldkit.eval_suite import render_dev_output, render_dev_report, summarize_suite


def trial(seed, reason, *, pose=None, **fields):
    return {"kind": "top_short", "garment": "private-shirt", "seed": seed,
            "pose": pose, "reason": reason, **fields}


def summary(*episodes):
    return summarize_suite(list(episodes), "work.fold", "dev")


class DevFeedbackTest(unittest.TestCase):
    def test_separates_pre_crash_measurements_and_keeps_output_trial_numbers(self):
        result = summary(
            trial(1000, "simulator_unstable", steps=237, stdout="reaching for hem",
                  checks={"scored_step": 209, "distances": [2, 0.8], "passed": [False, True]}),
            trial(1001, "budget", steps=600, checks={"scored_step": 599,
                  "distances": [0.9, 1.1], "passed": [True, False]}),
            trial(1002, "budget", steps=600, checks={"distances": [1.1], "passed": [False]}),
            trial(1003, "not_folded", steps=0))
        report = render_dev_report(result)
        at_budget, interrupted = report.split("#### Interrupted or stopped early")
        self.assertIn("| 2 | `budget` | 600 | 599 |", at_budget)
        self.assertIn("| 3 | `budget` | 600 | – |", at_budget)
        self.assertIn("| **Missed at last check** | | | | 1 of 2 | 1 of 1 | – |", at_budget)
        self.assertIn("| 1 | `simulator_unstable` | 237 | 209 |", interrupted)
        self.assertIn("| 4 | `not_folded` | 0 | – |", interrupted)
        self.assertIn("| **Missed at last check** | | | | 1 of 1 | 0 of 1 | – |", interrupted)
        self.assertIn("Trial 1: reaching for hem", interrupted)
        self.assertIn("trial 1 that did not fold: `simulator_unstable`", render_dev_output(result))

    def test_pairs_only_unique_recorded_outcomes_on_matching_starts(self):
        before = summary(trial(9801, "success"), trial(9802, "budget"),
                         trial(9803, "success"), trial(9803, "success"),
                         trial(9804, "success"), trial(9805, "success"),
                         trial(9806, "success"), trial(9807, "success"),
                         trial(9808, "success", pose=[0.1234] * 6), trial(9809, "success"))
        unknown_pose = trial(9809, "budget")
        del unknown_pose["pose"]
        after = summary(trial(9802, "success"), trial(9801, "simulator_unstable"),
                        trial(9803, "budget"), trial(9804, "budget"), trial(9804, "budget"),
                        trial(9805, "simulator_exited", error="max_restarts exhausted"),
                        trial(9806, "simulator_unstable", error="start/reset failed: simulator_unstable"),
                        trial(None, "budget"), trial(9808, "budget", pose=[0.5678] * 6),
                        trial(9807, "success"), unknown_pose)
        report = render_dev_report(after, before)
        self.assertIn("| `top_short` | 3 | 1 | 1 |", report)
        for private in ("private-shirt", "9801", "9808", "0.1234", "0.5678"):
            self.assertNotIn(private, report)
        self.assertNotIn("preceding evaluation", render_dev_report(after))
        self.assertIn("no uniquely matched starts", render_dev_report(after, {}))
        aggregate_only = {**after, "episodes": []}
        self.assertIn("no recorded per-trial failure details", render_dev_report(aggregate_only, before))

    def test_same_explicit_pose_overrides_different_seed_numbers(self):
        before = summary(trial(100, "success", pose=[0, 1, 2, 3, 4, 5]))
        after = summary(trial(200, "budget", pose=[0, 1, 2, 3, 4, 5]))
        self.assertIn("| `top_short` | 1 | 1 | 0 |", render_dev_report(after, before))
