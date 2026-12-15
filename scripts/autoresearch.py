#!/usr/bin/env python3
"""Practise, score, repeat: evolve one work/ library over several agent sessions.

Each round:
  1. Writes a Dev report for the agent: every earlier round's validation score
     per category, the work/ commit each belongs to, what the last session's
     changes did to the score, and the latest failures.
  2. Runs one practice session that starts from the latest work/.
  3. Runs the zero-shot Dev verifier (no model) on the work/ that session left.

Every session continues from the session before it. Nothing is promoted or
discarded automatically: the agent sees the scores and the git history and can
undo his own change, and each round's work/ stays in its results folder.
--only CATEGORY limits the sessions to one garment category.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
# Where submit-practice.py leaves each job's fetched results.
RESULTS = Path(os.environ.get("LAUNDRY_LOCAL_RESULTS") or REPO / "results")

from foldkit.autoresearch import (
    actor_failure,
    append_tsv,
    extract_round_cost,
    format_cat_cell,
    handover_problems,
    only_split,
    practice_interruption,
    render_history,
)
from foldkit.eval_suite import CATEGORIES, render_dev_output, render_dev_report
from foldkit.harnesses import SUPPORTED_HARNESSES, default_model_for_harness, validate_harness_model_pair
from foldkit.train_accounting import summarize_practice
from foldkit.train_variation import MODES as TRAIN_VARIATIONS, validate_pool


def _run_submit(sky_python: Path, args: list[str], dry_run: bool) -> Path | None:
    cmd = [str(sky_python), str(REPO / "scripts/submit-practice.py"), *args]
    print("+", " ".join(cmd), flush=True)
    if dry_run:
        return None
    before = set(RESULTS.glob("laundry-practice-*"))
    code = subprocess.run(cmd, cwd=str(REPO)).returncode
    after = sorted(set(RESULTS.glob("laundry-practice-*")) - before)
    if not after:
        raise RuntimeError(f"submit-practice.py (exit {code}) created no results directory")
    if code:
        # A practice job can fail after the model was paid for. If the session's
        # result came back, carry on so the spend is recorded; otherwise stop.
        if not list(after[-1].glob("practice-*/agent-result.json")):
            raise RuntimeError(f"submit-practice.py failed (exit {code}); partial results in {after[-1]}")
        print(f"submit-practice.py exited {code}, but the session's result was fetched; continuing.", flush=True)
    return after[-1]


def _latest_subdir(parent: Path, prefix: str) -> Path:
    matches = sorted(parent.glob(f"{prefix}*"))
    if not matches:
        raise RuntimeError(f"no {prefix}* directory found under {parent}")
    return matches[-1]


def _copy_work(src: Path, dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest)


def _record_row(tsv: Path, round_num: int, model: str, target_cat: str, target_garment: str,
                summary: dict, cost: float, decision: str, reason: str) -> None:
    append_tsv(tsv, {
        "round": round_num,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": model,
        "target_category": target_cat,
        "target_garment": target_garment,
        "dev_folded": summary["folded"],
        "dev_total": summary["total"],
        "dev_rate": f"{summary['rate']:.4f}",
        "pant_short": format_cat_cell(summary, "pant_short"),
        "pant_long": format_cat_cell(summary, "pant_long"),
        "top_short": format_cat_cell(summary, "top_short"),
        "top_long": format_cat_cell(summary, "top_long"),
        "median_steps": summary.get("median_steps_folded") or "",
        "unstable": summary.get("unstable", 0),
        "cost_usd": f"{cost:.2f}",
        "decision": decision,
        "reason": reason,
    })


def _head(work: Path) -> str | None:
    out = subprocess.run(["git", "-C", str(work), "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True)
    return out.stdout.strip() or None


def _summary_of(entry: dict) -> dict:
    return json.loads(Path(entry["summary_file"]).read_text())


def _research_seconds(runs):
    elapsed = [r.get("research_seconds") for r in runs]
    if any(type(s) is not int or s < 0 for s in elapsed):
        raise SystemExit("Missing or invalid Codex timing. Reconcile research_seconds in local_runs before resuming.")
    return sum(elapsed)


def _recover_practice(receipt):
    """The child may finish while the loop is interrupted, before state.json is updated."""
    try:
        record = json.loads(receipt.read_text())
        dest = Path(record["results"])
    except (json.JSONDecodeError, KeyError, TypeError):
        raise SystemExit(f"Incomplete local timing record in {receipt}. Check the existing job before resuming.")
    files = list(dest.glob("practice-*/agent-result.json"))
    if record.get("research_seconds") is None or len(files) != 1:
        raise SystemExit(f"Unresolved local session in {receipt}. Check the job and recover its results in {dest} "
                         "before resuming. No new practice was submitted.")
    print("Recovering previously submitted practice from", dest, flush=True)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="directory holding current/ (the latest work/), results.tsv, and state")
    parser.add_argument("--initial-work", type=Path, default=None,
                        help="work/ to start from; omit to start from scratch (empty work/)")
    parser.add_argument("--initial-summary", type=Path, default=None,
                        help="an existing Dev suite-summary.json for --initial-work, to skip scoring it again")
    parser.add_argument("--only", choices=list(CATEGORIES), default=None,
                        help="limit these sessions to one garment category (Dev still scores all four)")
    parser.add_argument("--note", default=None,
                        help="a message from you to the agent, put at the top of his DEV_REPORT.md "
                             "(text, or @FILE to read it from a file)")
    parser.add_argument("--train-split", type=Path, required=True, help="path to splits/train.json")
    parser.add_argument("--train-variation", choices=TRAIN_VARIATIONS,
                        help="vary Train pose, size and appearance, or also shape (default off, retained on resume)")
    parser.add_argument("--dev-split", type=Path, required=True, help="path to splits/dev.json")
    parser.add_argument("--demos", type=Path, default=None,
                        help="demonstrations file (scripts/extract-demos.py --pool) handed to practice sessions")
    parser.add_argument("--eval-module", default="work.fold")
    parser.add_argument("--harness", default="rho-agent", choices=list(SUPPORTED_HARNESSES))
    parser.add_argument("--harness-cmd", default="")
    parser.add_argument("--model", default=None)
    parser.add_argument("--reasoning-effort", default="medium", choices=["low", "medium", "high"])
    parser.add_argument("--train-budget", "--budget", type=int, default=600,
                        help="actions per Train episode (default 600). --budget is a Train-only alias.")
    parser.add_argument("--dev-budget", type=int, default=600,
                        help="actions per frozen Dev trial, independent of Train (default 600)")
    parser.add_argument("--episodes", type=int, default=32, help="practice starts per session")
    parser.add_argument("--max-attempts-per-start", type=int, default=3)
    parser.add_argument("--max-cost-per-round", type=float, default=15.0)
    parser.add_argument("--max-total-cost", type=float, default=40.0)
    parser.add_argument("--max-rounds", type=int, default=4)
    parser.add_argument("--env-file", type=Path, default=None,
                        help="optional .env file passed through to submit-practice.py")
    parser.add_argument("--sky-python", type=Path,
                        default=Path.home() / ".local/share/uv/tools/skypilot/bin/python")
    parser.add_argument("--dry-run", action="store_true",
                        help="print planned commands without launching SkyPilot jobs")
    args = parser.parse_args()
    if min(args.train_budget, args.dev_budget) <= 0:
        parser.error("Train and Dev action budgets must be positive")
    local = args.harness == "codex-local"
    if local:
        from foldkit.codex_local import WALL_SECONDS, checkpoint, used_episodes
        if args.harness_cmd or args.env_file:
            parser.error("codex-local uses the Mac's ChatGPT login, without --env-file or --harness-cmd")
    if args.model is None:
        args.model = "claude-fable-5-2" if args.harness == "rho-agent" else default_model_for_harness(args.harness)
    try:
        validate_harness_model_pair(args.harness, args.model)
    except ValueError as exc:
        parser.error(str(exc))

    if args.note and args.note.startswith("@"):
        args.note = Path(args.note[1:]).read_text()
    if args.initial_summary is not None and args.initial_work is None:
        parser.error("--initial-summary needs --initial-work")

    run_dir = args.run_dir.resolve()
    if args.dry_run:
        # Plan against a throwaway copy so a dry run leaves the run folder untouched.
        scratch = Path(tempfile.mkdtemp(prefix="autoresearch-dry-")) / "run"
        if run_dir.is_dir():
            shutil.copytree(run_dir, scratch, symlinks=True)
        run_dir = scratch
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "state.json").is_file() and "history" not in json.loads((run_dir / "state.json").read_text()):
        parser.error(f"{args.run_dir} was made by the earlier keep/discard loop; use a new --run-dir "
                     "(its code can still be the --initial-work)")
    current = run_dir / "current"
    tsv_path = run_dir / "results.tsv"
    state_path = run_dir / "state.json"
    state = json.loads(state_path.read_text()) if state_path.is_file() else {
        "completed_rounds": 0, "total_cost_usd": 0.0, "history": [], "started": False,
    }
    if args.train_variation is None:
        args.train_variation = state.get("train_variation", "off")

    if local:
        state.setdefault("experiment", args.run_dir.name)

    def save_state():
        temp = state_path.with_suffix(".tmp")
        temp.write_text(json.dumps(state, indent=2))
        temp.replace(state_path)

    def dev_eval(work: Path) -> dict:
        if args.dry_run:
            raise SystemExit(f"[dry-run] Would resume Dev verification only ({args.dev_budget} actions per trial).")
        res = _run_submit(args.sky_python, [
            "--prior-work", str(work),
            "--eval-suite", str(args.dev_split),
            "--eval-module", args.eval_module,
            "--budget", str(args.dev_budget),
        ], dry_run=False)
        summary = json.loads((_latest_subdir(res, "suite-") / "suite-summary.json").read_text())
        if summary.get("action_budget", args.dev_budget) != args.dev_budget:
            raise SystemExit("Dev reported a different action budget. Check the suite before recording this score.")
        return summary

    def record(round_num: int, work: Path, summary: dict, cost: float, label: str, note: str,
               interruption: str | None = None):
        file = run_dir / f"round-{round_num:02d}-summary.json"
        file.write_text(json.dumps(summary, indent=2))
        entry = {"round_cost_usd": cost, "round": round_num, "commit": _head(work), "only": args.only if round_num else None,
                 "work": str(work), "summary_file": str(file)}
        if interruption:
            entry["practice_interruption"] = interruption
            note += f". Practice interrupted. {interruption}"
        if round_num:
            entry["train"] = state["pending_eval"]["train"]
        state["history"].append(entry)
        _record_row(tsv_path, round_num, args.model if round_num else "baseline", (args.only or "all") if round_num else "-",
                    "train_pool" if round_num else "-", summary, cost, label, note)

    train_split = args.train_split
    if args.only:
        train_split = run_dir / f"train-only-{args.only}.json"
        train_split.write_text(json.dumps(only_split(json.loads(args.train_split.read_text()), args.only), indent=1))
    if args.train_variation != "off":
        try:
            validate_pool(json.loads(train_split.read_text())["garments"])
        except (OSError, KeyError, TypeError, ValueError) as exc:
            parser.error(f"invalid Train pool for --train-variation: {exc}")

    # Round 0: score the starting library, unless there is none or its score was given.
    if not state["started"]:
        if args.initial_work is not None:
            if not args.initial_work.is_dir():
                parser.error(f"--initial-work is not a directory: {args.initial_work}")
            _copy_work(args.initial_work, current)
            # current/ is overwritten every round, so round 0 keeps its own copy.
            start = run_dir / "round-00-work"
            _copy_work(args.initial_work, start)
            if args.initial_summary is not None:
                summary = json.loads(args.initial_summary.read_text())
                note = f"starting library, score from {args.initial_summary}"
            elif args.dry_run:
                print(f"[dry-run] Would first score --initial-work on Dev ({args.dev_budget} actions per trial).")
                return
            else:
                print("=== Round 0: scoring the starting library on Dev ===", flush=True)
                summary = dev_eval(start)
                note = "starting library"
            record(0, start, summary, 0.0, "BASELINE", note)
        else:
            print("=== Starting from scratch (empty work/) ===", flush=True)
        state["started"] = True
        save_state()
    elif args.initial_work is not None:
        print(f"Note: this run has already started, so --initial-work is ignored; continuing from {current}.",
              flush=True)

    for round_idx in range(state["completed_rounds"] + 1, args.max_rounds + 1):
        attempts = [r for r in state.get("local_runs", []) if r["round"] == round_idx]
        if attempts and not local:
            parser.error("resume this interrupted codex-local round with --harness codex-local")
        pending = state.get("pending_eval")
        if local and pending and not Path(pending["practice_dir"]).is_dir():
            raise SystemExit("Pending Dev checkpoint is missing. Recover it before resuming.")
        if pending and pending.get("round") == round_idx and Path(pending["practice_dir"]).is_dir():
            failure = actor_failure(Path(pending["practice_dir"]))
            if failure:
                # Its spend is already in total_cost_usd; practise this round again.
                print(f"Round {round_idx}: dropping pending practice {pending['practice_dir']} ({failure}).", flush=True)
                pending = state["pending_eval"] = None
                save_state()
        if pending and pending.get("round") == round_idx and Path(pending["practice_dir"]).is_dir():
            practice_dir = Path(pending["practice_dir"])
            round_cost = float(pending.get("round_cost", 0.0))
            print(f"\n=== Round {round_idx}: resuming Dev verifier for {practice_dir} ===", flush=True)
        else:
            if not local and state["total_cost_usd"] >= args.max_total_cost:
                print(f"Stopping: total spend ${state['total_cost_usd']:.2f} >= ${args.max_total_cost:.2f}.", flush=True)
                break
            history = [{**h, "summary": _summary_of(h)} for h in state["history"]]
            report = ""
            if history:
                last = history[-1]
                if last["round"] and "practice_interruption" not in last and last.get("work"):
                    # Runs recorded before simulator interruptions were included in state.json.
                    last["practice_interruption"] = practice_interruption(Path(last["work"]).parent)
                previous = history[-2]["summary"] if len(history) > 1 else None
                report = render_history(history) + "\n" + render_dev_report(history[-1]["summary"], previous)
                problems = state.get("handover_problems") or []
                if problems:
                    report += (
                        "\n## Problems the harness found in the library you inherit\n\n"
                        "Found when the last session ended (details in the newest "
                        "`work/logs/session-*/checks.txt`). Fix these first.\n\n"
                        + "".join(f"- {line}\n" for line in problems)
                    )
            if args.only:
                report += (
                    f"\n## This session: `{args.only}` only\n\n"
                    f"This session offers only `{args.only}` practice garments. Work on that category. "
                    "Validation still scores all four, so leave the other categories' code paths and "
                    "the garment classifier working.\n"
                )
            if args.note and args.note.strip():
                report = f"## Note from the operator\n\n{args.note.strip()}\n\n" + report
            dev_report_path = run_dir / f"round-{round_idx:02d}-dev-report.md"
            dev_report_path.write_text(report)
            dev_output_path = run_dir / f"round-{round_idx:02d}-dev-output.md"
            if history:
                sheets = dev_output_path.with_suffix(".frames")
                dev_output_path.write_text(render_dev_output(history[-1]["summary"], sheets))

            cap = max(1.0, min(args.max_cost_per_round, args.max_total_cost - state["total_cost_usd"]))
            consumed = state.get("local_episodes_used", 0) if local else 0
            episodes = args.episodes - consumed
            if episodes <= 0:
                raise SystemExit("No practice slots remain for this interrupted round. Increase --episodes to extend it.")
            seed_base = 100 + ((round_idx - 1) * 100 + consumed) % 800
            if local:
                if any(r.get("train_budget", args.train_budget) != args.train_budget for r in attempts):
                    parser.error("resume this round with its original --train-budget")
                remaining = WALL_SECONDS - _research_seconds(attempts)
                if remaining <= 0:
                    raise SystemExit("No researcher time remains for this round. No new practice was submitted.")
                receipt = run_dir / f"round-{round_idx:02d}-attempt-{len(attempts)+1:02d}-time.json"
                limit = f"ChatGPT allowance, {episodes} episodes, {remaining}s remaining"
            else:
                limit = f"cap=${cap:.2f}"
            print(f"\n=== Round {round_idx}: practice ({args.model}, {args.only or 'all categories'}, "
                  f"{limit}, seed_base={seed_base}) ===", flush=True)
            submit_args = [
                "--train-split", str(train_split),
                "--seed-base", str(seed_base),
                "--episodes", str(episodes),
                "--max-attempts-per-start", str(args.max_attempts_per_start),
                "--budget", str(args.train_budget),
                "--harness", args.harness,
                "--model", args.model,
                "--reasoning-effort", args.reasoning_effort,
            ]
            if args.train_variation != "off":
                submit_args += ["--train-variation", args.train_variation]
            if local:
                if (attempts or receipt.exists()) and args.train_variation != state.get("train_variation", "off"):
                    parser.error("resume this round with its original --train-variation")
                submit_args += ["--local-seconds", str(remaining), "--local-receipt", str(receipt)]
            else:
                submit_args += ["--max-cost", f"{cap:.2f}"]
            if report:
                submit_args += ["--dev-report", str(dev_report_path)]
            if history:
                submit_args += ["--dev-output", str(dev_output_path)]
                if sheets.is_dir() and "DEV_FRAMES/" in dev_output_path.read_text():
                    submit_args += ["--dev-frames", str(sheets)]
            archives = {Path(entry["work"]).parent / "experience" for entry in state["history"]}
            archives.update(Path(path) for path in state.get("practice_archives", []))
            for archive in sorted(archives):
                if archive.is_dir():
                    submit_args += ["--experience", str(archive)]
            if args.demos is not None:
                submit_args += ["--demos", str(args.demos)]
            if args.harness_cmd:
                submit_args += ["--harness-cmd", args.harness_cmd]
            if local and state.get("local_checkpoint"):
                prior = Path(state["local_checkpoint"])
                if not checkpoint(prior):
                    raise SystemExit("Saved practice checkpoint is missing or has changed.")
                submit_args += ["--prior-work", str(prior / "work")]
            elif current.exists():
                submit_args += ["--prior-work", str(current)]
            if args.env_file is not None:
                submit_args += ["--env-file", str(args.env_file)]
            if local and receipt.exists():
                practice_res = _recover_practice(receipt)
            else:
                # Save before submitting so a recovered local receipt reuses the same mode.
                if state.get("train_variation") != args.train_variation:
                    state["train_variation"] = args.train_variation
                    save_state()
                practice_res = _run_submit(args.sky_python, submit_args, args.dry_run)
            if args.dry_run:
                print(f"[dry-run] Would next score the session's work/ on Dev ({args.dev_budget} actions per trial).")
                return

            practice_dir = _latest_subdir(practice_res, "practice-")
            archive = practice_dir / "experience"
            if archive.is_dir():
                state.setdefault("practice_archives", []).append(str(archive.resolve()))
            round_cost = extract_round_cost(practice_dir)
            state["total_cost_usd"] = round(state["total_cost_usd"] + round_cost, 4)
            failure = actor_failure(practice_dir)
            train = summarize_practice([Path(r["practice_dir"]) for r in attempts] + [practice_dir])
            train["action_budget"] = args.train_budget
            train["train_variation"] = args.train_variation
            if local:
                valid = checkpoint(practice_dir)
                attempt = json.loads((practice_dir / "agent-result.json").read_text())
                elapsed = attempt.get("research_seconds")
                if receipt.exists():
                    timing = json.loads(receipt.read_text())
                    if Path(timing["results"]) != practice_res or timing["research_seconds"] != elapsed:
                        raise SystemExit(f"Local timing and fetched session disagree. Check {receipt}.")
                total = _research_seconds([*attempts, attempt])
                if total > WALL_SECONDS:
                    raise SystemExit("Recorded research time exceeded the round budget. Check the session ledger.")
                train.update(research_seconds=total, research_seconds_left=WALL_SECONDS-total)
                state.setdefault("local_runs", []).append(dict(
                    round=round_idx, practice_dir=str(practice_dir), usage=attempt.get("usage", {}),
                    status=attempt.get("status"), model=args.model, research_seconds=elapsed,
                    train_budget=args.train_budget))
                if valid:
                    state["local_checkpoint"] = str(practice_dir)
            (run_dir / f"round-{round_idx:02d}-train.json").write_text(json.dumps(train, indent=2))
            print(f"Round {round_idx} Train:", train, flush=True)
            if local and (failure or not valid):
                state["local_episodes_used"] = consumed + used_episodes(practice_dir)
                state["pending_eval"] = None
                save_state()
                issue = failure or "no verified work.fold checkpoint"
                raise SystemExit(f"Round {round_idx} paused before Dev: {issue}. "
                                 f"Saved {practice_dir}. {WALL_SECONDS-total}s researcher time left.")
            if failure:
                # Never score or continue from a session the provider cut off:
                # record the spend, leave the round open, and stop.
                state["pending_eval"] = None
                save_state()
                raise SystemExit(
                    f"Round {round_idx} aborted before Dev eval: {failure}. "
                    f"Spend ${round_cost:.2f} recorded; rerun to repeat this round."
                )
            # Saved before the Dev eval so an interrupted eval neither loses the
            # spend nor repeats the practice.
            state["pending_eval"] = {"round": round_idx, "practice_dir": str(practice_dir),
                                     "round_cost": round_cost, "train": train, "dev_budget": args.dev_budget}
            save_state()

        pending = state["pending_eval"]
        if pending.get("dev_budget", args.dev_budget) != args.dev_budget:
            parser.error("resume pending Dev with its original --dev-budget")
        if "train" not in pending:
            pending["train"] = summarize_practice([practice_dir])
        work = practice_dir / "work"
        if local and not checkpoint(practice_dir):
            raise SystemExit("Refusing to evaluate unverified local practice work.")
        interruption = practice_interruption(practice_dir)
        if interruption:
            print(f"Round {round_idx} practice was interrupted. {interruption}", flush=True)
        print(f"=== Round {round_idx}: zero-shot Dev verifier (no model) ===", flush=True)
        summary = dev_eval(work)
        before = _summary_of(state["history"][-1])["folded"] if state["history"] else 0
        failed_checks, leak = handover_problems(practice_dir)
        if leak:
            failed_checks.append(
                "Control code mentions the practice-only `fold_checks` key, which evaluation never "
                f"provides ({leak}). Remove it from the library; keep such code in scratch/ or tests.")
        state["handover_problems"] = failed_checks
        _copy_work(work, current)
        record(round_idx, work, summary, round_cost, "SCORED", f"folds {before} -> {summary['folded']}", interruption)
        state["pending_eval"] = None
        state.pop("local_checkpoint", None)
        state.pop("local_episodes_used", None)
        state["completed_rounds"] = round_idx
        save_state()
        cats = ", ".join(f"{c}={format_cat_cell(summary, c)}" for c in CATEGORIES)
        spend = ("ChatGPT plan" if local else
                 f"round_cost=${round_cost:.2f} | total_cost=${state['total_cost_usd']:.2f}")
        print(f"Round {round_idx}: dev {before} -> {summary['folded']}/{summary['total']} [{cats}] | "
              f"{spend} | work: {work}",
              flush=True)
        if interruption and round_idx < args.max_rounds:
            print("Stopping before the next paid practice round because simulator recovery failed.", flush=True)
            break

    if state["history"]:
        best = max(state["history"], key=lambda h: (_summary_of(h)["folded"], h["round"]))
        print(f"Best so far: round {best['round']} ({_summary_of(best)['folded']} folds), work at {best['work']}",
              flush=True)


if __name__ == "__main__":
    main()
