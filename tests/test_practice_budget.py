import asyncio
from contextlib import redirect_stderr
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from foldkit import Robot
from foldkit.bridge import Session
from foldkit.budget import remaining_budget
from foldkit.harnesses import run_harness


class PracticeBudgetTests(unittest.TestCase):
    def test_live_rho_usage_counts_turns_and_compaction_spend_before_tool_feedback(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = root / "private"
            store.mkdir()
            robot = Robot()
            sdk = MagicMock()
            session = sdk.SessionStore.return_value.create_session.return_value
            session.state.usage = {"cost_usd": 0.0}
            budgets = []

            async def run(prompt, *, max_turns, on_event):
                budgets.append(robot.budget())
                session.state.usage["cost_usd"] = 1.25
                on_event(SimpleNamespace(type="api_call_complete", usage={"call_index": 1}))
                budgets.append(robot.budget())
                session.state.usage["cost_usd"] += 0.50
                on_event(SimpleNamespace(type="compact_end", content="private trace text"))
                budgets.append(robot.budget())
                on_event(SimpleNamespace(type="text", content="private model output"))
                return SimpleNamespace(status="completed", text="", usage={})

            session.run = run
            with patch.dict("sys.modules", {"rho_agent": sdk, "rho_agent.client.pricing": MagicMock()}), \
                    patch.dict("os.environ"), patch("time.time", return_value=123456), \
                    patch.object(robot, "_work_dir", return_value=root / "work"), \
                    patch.object(robot, "_post", return_value={"episodes_left": 4}):
                asyncio.run(run_harness(
                    "rho-agent", prompt="fold", system_prompt="", workspace=root, store_dir=store,
                    model="claude-fable-5-2", api_key="private-credential", reasoning_effort="medium",
                    max_cost_usd=5, max_wall_seconds=600, max_turns=4, session_phase="practice"))
            self.assertEqual([b["model_calls_left"] for b in budgets], [4, 3, 3])
            self.assertEqual([b["estimated_usd_left"] for b in budgets], [5, 3.75, 3.25])
            self.assertEqual([b["session_seconds_left"] for b in budgets], [600, 600, 600])
            self.assertNotIn("private", (root / "session.json").read_text())

    def test_cli_trial_reports_unknown_live_usage_even_when_caller_only_prints_reason(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch("foldkit.harnesses._run_codex", return_value=object()):
                asyncio.run(run_harness(
                    "codex", prompt="", system_prompt="", workspace=root, store_dir=root,
                    model="gpt-6.2-sol", api_key="private-credential", reasoning_effort="medium",
                    max_cost_usd=5, max_wall_seconds=600, max_turns=4, session_phase="practice"))
            robot = Robot()
            with patch.object(robot, "_work_dir", return_value=root / "work"), \
                    patch.object(robot, "_post", return_value={"action_budget": 600}), \
                    patch.object(robot, "_run_trial", return_value={"reason": "success", "episodes_left": 3}), \
                    redirect_stderr(io.StringIO()) as stderr:
                row = robot.trial()
            self.assertEqual(row["reason"], "success")
            self.assertIsNone(row["budget"]["model_calls_left"])
            self.assertIsNone(row["budget"]["estimated_usd_left"])
            self.assertIn("model calls unknown", stderr.getvalue())
            self.assertIn("new episodes 3", stderr.getvalue())
            self.assertIn("model budget (estimated) unknown", stderr.getvalue())

    def test_episode_query_does_not_need_a_frame_or_spend_an_episode(self):
        session = Session("shirt", "top_short", 100, 600, io.StringIO(), episodes=5)
        self.assertIsNone(session.frame)
        for _ in range(2):
            self.assertEqual(session.handle("/actor/budget", {}), {"episodes_left": 4})
        session.ended = "actor_timeout"
        self.assertEqual(session.handle("/actor/budget", {}), {"episodes_left": 0})

    def test_old_session_files_keep_unmeasured_counters_unknown(self):
        status = remaining_budget({"deadline_unix": 0, "max_cost_usd": 5}, 0)
        self.assertEqual(status, {"session_seconds_left": 0, "episodes_left": 0, "model_calls_left": None,
                                  "estimated_usd_left": None})
