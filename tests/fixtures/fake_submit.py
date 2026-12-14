#!/usr/bin/env python3
"""Stand-in for the SkyPilot python: `fake_submit.py submit-practice.py ARGS` makes a results folder."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

args = sys.argv[2:]
results = Path(os.environ["LAUNDRY_LOCAL_RESULTS"])
with Path(os.environ["FAKE_LOG"]).open("a") as log:
    log.write(json.dumps(args) + "\n")
serial = len(list(results.glob("laundry-practice-*")))
res = results / f"laundry-practice-{serial:04d}"
git = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
if "--eval-suite" in args:
    if os.environ.get("FAKE_FAIL_EVAL"):
        sys.exit(3)
    folds = [int(x) for x in os.environ["FAKE_FOLDS"].split(",")]
    n = folds[min(len(list(results.glob("*/suite-*"))), len(folds) - 1)]
    out = res / "suite-x"
    out.mkdir(parents=True)
    cats = ["pant_short", "pant_long", "top_short", "top_long"]
    summary = {"suite": "dev", "module": "work.fold", "folded": n, "total": 32, "rate": n / 32,
               "median_steps_folded": 299, "unstable": 0, "errors": 0, "episodes": [],
               "by_category": {c: {"folded": n // 4, "total": 8, "rate": n / 32, "median_steps": None,
                                   "unstable": 0, "errors": 0} for c in cats}}
    (out / "suite-summary.json").write_text(json.dumps(summary))
else:
    work = res / "practice-x" / "work"
    work.mkdir(parents=True)
    if "--prior-work" in args:
        subprocess.run(["cp", "-R", args[args.index("--prior-work") + 1] + "/.", str(work)], check=True)
    else:
        subprocess.run(["git", "init", "-q", str(work)], check=True)
    (work / "fold.py").write_text(f"ROUND = {serial}\n")
    subprocess.run([*git, "-C", str(work), "add", "-A"], check=True)
    subprocess.run([*git, "-C", str(work), "commit", "-qm", f"session {serial}"], check=True)
    fatal = bool(os.environ.get("FAKE_FATAL"))
    (work.parent / "agent-result.json").write_text(json.dumps({
        "status": "error: billing" if fatal else "completed",
        "text": "You have no credits remaining" if fatal else "",
        "usage": {"total_cost_usd": 2.5, "total_input_tokens": 10, "num_turns": 3}}))
    if os.environ.get("FAKE_RESET_STALL"):
        reason = "simulator_reset_stall_120s"
        (work.parent / "episode.jsonl").write_text(
            json.dumps({"event": "episode_end", "episode": 19, "reason": reason}) + "\n"
            + json.dumps({"event": "end", "reason": reason}) + "\n")
    if os.environ.get("FAKE_JOB_FAILS"):
        sys.exit(1)  # the job failed after the session's result was fetched
    if "--harness" in args and args[args.index("--harness")+1] == "codex-local":
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from foldkit.work_guard import SnapshotStore
        store = SnapshotStore(work.parent/"verified-work")
        store.record(work, episode=0, step=0)
        (work.parent/"work-guard.json").write_text(json.dumps(store.enforce(work)))
        (work.parent/"episode.jsonl").write_text(
            '{"event":"start","episode":0,"task":{"garment_name":"fixture","seed":1}}\n'
            '{"event":"episode_end","episode":0,"reason":"success","targets_issued":59}\n')
        (work.parent/"experience").mkdir()
        seconds = int(os.environ.get("FAKE_SECONDS", "125"))
        Path(args[args.index("--local-receipt")+1]).write_text(json.dumps({
            "research_seconds": seconds, "results": str(res)}))
        (work.parent/"agent-result.json").write_text(json.dumps({
            "research_seconds": seconds,
            "status": "error" if fatal else "completed",
            "fatal_error": "usage limit" if fatal else None, "usage": {"total_input_tokens": 100}}))
