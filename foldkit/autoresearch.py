"""Pure reporting and logging logic for the practise-score-repeat loop."""
from __future__ import annotations

import json
from pathlib import Path

from .eval_suite import CATEGORIES
from .harnesses import fatal_provider_error

TSV_COLUMNS = (
    "round", "timestamp", "model", "target_category", "target_garment",
    "dev_folded", "dev_total", "dev_rate",
    "pant_short", "pant_long", "top_short", "top_long",
    "median_steps", "unstable", "cost_usd", "decision", "reason",
)


def render_history(history: list[dict]) -> str:
    """The score of every round so far, as one table.

    ``history`` holds one entry per scored round, oldest first:
    {"round", "commit" (work/ HEAD that was scored), "only" (category the session
    was limited to, or None), "summary" (the Dev suite summary)}.
    """
    if not history:
        return ""
    cats = [c for c in CATEGORIES if any(c in (h["summary"].get("by_category") or {}) for h in history)]

    def cell(entry, cat):
        return format_cat_cell(entry["summary"], cat)

    lines = [
        "## Score history",
        "",
        "Zero-shot validation after each session, on the same held-out starts every time. "
        "`work/` commit is the library that was scored; `git -C work log` has them all.",
        "",
        "| Round | Session worked on | `work/` commit | Overall | " + " | ".join(f"`{c}`" for c in cats) + " |",
        "|---|---|---|---:|" + "---:|" * len(cats),
    ]
    for h in history:
        what = "starting library" if h["round"] == 0 else (f"`{h['only']}` only" if h.get("only") else "all categories")
        lines.append(f"| {h['round']} | {what} | `{h.get('commit') or '?'}` | "
                     f"{h['summary']['folded']}/{h['summary']['total']} | "
                     + " | ".join(cell(h, c) for c in cats) + " |")
    last = history[-1]
    lines += ["", f"The library in `work/` now is round {last['round']}'s (commit `{last.get('commit') or '?'}`)."]
    if len(history) > 1 and last.get("round_cost_usd", 0) > 0:
        prev = history[-2]["summary"]
        if prev.get("total") == last["summary"].get("total"):
            delta = last["summary"]["folded"] - prev["folded"]
            cost = last["round_cost_usd"]
            lines += ["", f"Last round: {delta:+d} Dev folds for ${cost:.2f} in model spend "
                      f"({delta / cost:+.2f} net folds per model dollar)."]
    for entry in history:
        if entry.get("practice_interruption"):
            lines += ["", f"Round {entry['round']} practice was interrupted. {entry['practice_interruption']}"]
    return "\n".join(lines) + "\n"


def only_split(split: dict, only: str) -> dict:
    """A train split limited to one category, for a session told to work on it alone."""
    garments = (split.get("garments") or {}).get(only)
    if not garments:
        raise ValueError(f"the train split has no {only} garments")
    return {**split, "garments": {only: list(garments)}}


def extract_round_cost(practice_dir: Path) -> float:
    """Sum total_cost_usd from agent-result.json and consolidation-result.json."""
    total = 0.0
    for name in ("agent-result.json", "consolidation-result.json"):
        file = practice_dir / name
        if file.is_file():
            data = json.loads(file.read_text())
            total += float((data.get("usage") or {}).get("total_cost_usd", 0.0))
    return round(total, 4)


def practice_interruption(practice_dir: Path) -> str | None:
    """A terminal simulator failure, independent of whether the agent finished its notes."""
    log = practice_dir / "episode.jsonl"
    if not log.is_file():
        return None
    episode = None
    with log.open() as events:
        for line in events:
            # Skip the high-volume action and sensor records.
            if '"episode_end"' not in line and '"end"' not in line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue  # A killed process can leave a partial last line.
            if event.get("event") == "episode_end":
                episode = event.get("episode")
            if event.get("event") == "end":
                reason = str(event.get("reason") or "")
                if reason.startswith(("simulator_reset_stall_", "simulator_boot_stall_", "simulator_exited")):
                    when = f" during episode {episode + 1}" if isinstance(episode, int) else ""
                    return f"The simulator stopped{when} ({reason})."
    return None


def actor_failure(practice_dir: Path) -> str | None:
    """Why a practice session must not be scored, or None if it ran normally.

    A session that died on a billing/credential error, or errored before any
    model call, leaves either nothing new or work cut off mid-experiment.
    """
    file = practice_dir / "agent-result.json"
    if not file.is_file():
        return "practice produced no agent-result.json"
    data = json.loads(file.read_text())
    status = str(data.get("status") or "")
    if data.get("fatal_error"):
        return f"fatal provider error: {data['fatal_error']}"
    if not status.startswith("error"):
        return None
    fatal = fatal_provider_error(status, str(data.get("text") or ""))
    if fatal:
        return f"fatal provider error: {fatal}"
    usage = data.get("usage") or {}
    tokens = int(usage.get("total_input_tokens", 0) or 0) + int(usage.get("total_output_tokens", 0) or 0)
    if tokens == 0 and int(usage.get("num_turns", 0) or 0) == 0:
        return f"actor ended with status {status!r} and no recorded model usage"
    return None


def handover_problems(practice_dir: Path) -> tuple[list[str], str | None]:
    """What the scripted hand-over found wrong with a practised library.

    Returns (failed checks, one line each, for the next Dev report) and, when
    control code reads the practice-only scorer feedback, a description of
    where: that library does not do at evaluation what it did in practice.
    """
    file = practice_dir / "finalize-result.json"
    if not file.is_file():
        return [], None
    report = json.loads(file.read_text())
    failed, leak = [f"hand-over step failed: {e}" for e in report.get("errors") or []], None
    stale = False
    for check in report.get("checks") or []:
        cmd = str(check.get("cmd") or "")
        last = (str(check.get("tail") or "").strip().splitlines() or [""])[-1][:200]
        if check.get("stale"):
            stale = True  # ran on code the work guard has since replaced
        elif check.get("returncode") == 0:
            continue
        elif cmd.startswith("(scan)"):
            leak = last or "control code reads fold_checks"
        else:
            failed.append(f"`{cmd}` failed (exit {check['returncode']}): {last}")
    if stale:
        failed.append("The work guard put back earlier, simulator-tested control code after the import "
                      "and offline-test checks ran, so those were not checked on this library. Run them first.")
    return failed, leak


def append_tsv(path: Path, row: dict) -> None:
    """Append one autoresearch record to results.tsv, writing the header if new."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8") as fh:
        if write_header:
            fh.write("\t".join(TSV_COLUMNS) + "\n")
        values = []
        for col in TSV_COLUMNS:
            val = row.get(col, "")
            values.append("" if val is None else str(val).replace("\t", " ").replace("\n", " "))
        fh.write("\t".join(values) + "\n")


def format_cat_cell(summary: dict, cat: str) -> str:
    stats = (summary.get("by_category") or {}).get(cat)
    if not stats:
        return "-"
    return f"{stats['folded']}/{stats['total']}"
