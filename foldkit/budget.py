"""Public practice counters. Only numeric usage and session limits reach the workspace."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time


@dataclass(frozen=True)
class SessionBudget:
    path: Path
    phase: str
    deadline_unix: float
    max_model_calls: int
    max_cost_usd: float

    def publish(self, model_calls_used=None, estimated_usd_used=None):
        # The policy and its researcher can read from separate processes during updates.
        record = {
            "phase": self.phase,
            "deadline_unix": self.deadline_unix,
            "max_model_calls": self.max_model_calls,
            "max_cost_usd": self.max_cost_usd,
            "model_calls_used": model_calls_used,
            "estimated_usd_used": estimated_usd_used,
        }
        tmp = NamedTemporaryFile(mode="w", dir=self.path.parent, delete=False)
        try:
            with tmp:
                json.dump(record, tmp)
            os.replace(tmp.name, self.path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def remaining_budget(session, episodes_left):
    """Older session files contain caps only; unsupported counters stay unknown."""
    deadline = session.get("deadline_unix")
    calls, max_calls = session.get("model_calls_used"), session.get("max_model_calls")
    spent, max_cost = session.get("estimated_usd_used"), session.get("max_cost_usd")
    return {
        "session_seconds_left": round(max(0, deadline - time.time()), 1) if deadline is not None else None,
        "episodes_left": episodes_left,
        "model_calls_left": max(0, max_calls - calls) if calls is not None and max_calls is not None else None,
        "estimated_usd_left": (round(max(0, max_cost - spent), 4)
                               if spent is not None and max_cost is not None else None),
    }


def budget_line(budget):
    seconds, dollars = budget["session_seconds_left"], budget["estimated_usd_left"]
    minutes = "unknown" if seconds is None else f"{seconds / 60:.1f}"
    money = "unknown" if dollars is None else f"${dollars:.2f}"
    calls, episodes = budget["model_calls_left"], budget["episodes_left"]
    return (f"Practice remaining | minutes {minutes} | new episodes {episodes if episodes is not None else 'unknown'}"
            f" | model calls {calls if calls is not None else 'unknown'} | model budget (estimated) {money}")
