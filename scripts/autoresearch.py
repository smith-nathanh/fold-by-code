#!/usr/bin/env python3
"""Karpathy-style multi-round autoresearch loop for evolving work/ across garments.

Each round:
  1. Prepares a sanitized dev-report.md from the current champion's Dev score
     and any recent discarded-round lessons.
  2. Selects the weakest Dev garment category from splits/train.json with fresh
     random practice seeds spanning the full table workspace.
  3. Runs a Researcher session (e.g. claude-fable-5-2) inheriting champion work/.
  4. Runs the $0-LLM zero-shot Dev verifier (--eval-suite) on candidate work/.
  5. Applies KEEP/DISCARD with a per-category regression guard and logs results.tsv.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from foldkit.autoresearch import (
    actor_failure,
    append_tsv,
    extract_round_cost,
    format_cat_cell,
    load_train_split,
    meets_target,
    pick_next_target,
    should_keep,
)
from foldkit.eval_suite import CATEGORIES, load_suite, render_dev_report, summarize_suite
from foldkit.harnesses import SUPPORTED_HARNESSES, default_model_for_harness, validate_harness_model_pair


def _run_submit(sky_python: Path, args: list[str], dry_run: bool) -> Path | None:
    cmd = [str(sky_python), str(REPO / "scripts/submit-practice.py"), *args]
    print("+", " ".join(cmd), flush=True)
    if dry_run:
        return None
    before = set((REPO / "results").glob("laundry-practice-*"))
    subprocess.run(cmd, cwd=str(REPO), check=True)
    after = sorted(set((REPO / "results").glob("laundry-practice-*")) - before)
    if not after:
        raise RuntimeError("submit-practice.py finished without creating a results directory")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="directory holding champion/, results.tsv, and state")
    parser.add_argument("--initial-work", type=Path, default=None,
                        help="optional starting work/ repo; omit to start from scratch (empty work/)")
    parser.add_argument("--train-split", type=Path, required=True, help="path to splits/train.json")
    parser.add_argument("--dev-split", type=Path, required=True, help="path to splits/dev.json")
    parser.add_argument("--eval-module", default="work.fold")
    parser.add_argument("--harness", default="rho-agent",
                        choices=list(SUPPORTED_HARNESSES))
    parser.add_argument("--harness-cmd", default="")
    parser.add_argument("--model", default=None)
    parser.add_argument("--reasoning-effort", default="medium", choices=["low", "medium", "high"])
    parser.add_argument("--mode", default="agent-driven",
                        choices=["agent-driven", "single-category"],
                        help="agent-driven: agent switches freely across splits/train.json; "
                             "single-category: outer loop picks one weakest category per round")
    parser.add_argument("--budget", type=int, default=600)
    parser.add_argument("--episodes", type=int, default=None,
                        help="episodes per round (defaults to 32 for agent-driven, 16 for single-category)")
    parser.add_argument("--max-attempts-per-start", type=int, default=3)
    parser.add_argument("--seeds-per-round", type=int, default=8)
    parser.add_argument("--max-cost-per-round", type=float, default=None,
                        help="per-round USD cap (defaults to 15.0 for agent-driven, 10.0 for single-category)")
    parser.add_argument("--max-total-cost", type=float, default=40.0)
    parser.add_argument("--max-rounds", type=int, default=None,
                        help="max rounds (defaults to 4 for agent-driven, 8 for single-category)")
    parser.add_argument("--target-rate", type=float, default=None,
                        help="optional overall Dev rate early-stop threshold (default: disabled)")
    parser.add_argument("--min-category-rate", type=float, default=0.625,
                        help="per-category minimum Dev rate required alongside --target-rate")
    parser.add_argument("--plateau-rounds", type=int, default=None,
                        help="consecutive discards before stopping (defaults to 2 for agent-driven, 3 for single-category)")
    parser.add_argument("--max-category-drop", type=int, default=1)
    parser.add_argument("--env-file", type=Path, default=None,
                        help="optional .env file passed through to submit-practice.py")
    parser.add_argument("--sky-python", type=Path,
                        default=Path.home() / ".local/share/uv/tools/skypilot/bin/python")
    parser.add_argument("--dry-run", action="store_true",
                        help="print planned commands without launching SkyPilot jobs")
    args = parser.parse_args()
    if args.model is None:
        args.model = "claude-fable-5-2" if args.harness == "rho-agent" else default_model_for_harness(args.harness)
    try:
        validate_harness_model_pair(args.harness, args.model)
    except ValueError as exc:
        parser.error(str(exc))
    if args.episodes is None:
        args.episodes = 32 if args.mode == "agent-driven" else 16
    if args.max_cost_per_round is None:
        args.max_cost_per_round = 15.0 if args.mode == "agent-driven" else 10.0
    if args.max_rounds is None:
        args.max_rounds = 4 if args.mode == "agent-driven" else 8
    if args.plateau_rounds is None:
        args.plateau_rounds = 2 if args.mode == "agent-driven" else 3

    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    champion_dir = run_dir / "champion"
    champion_summary_path = run_dir / "champion-summary.json"
    tsv_path = run_dir / "results.tsv"
    lessons_path = run_dir / "failed-lessons.md"
    state_path = run_dir / "state.json"

    train_garments = load_train_split(args.train_split)
    state = json.loads(state_path.read_text()) if state_path.is_file() else {
        "completed_rounds": 0, "total_cost_usd": 0.0, "plateau": 0,
    }

    if not champion_dir.exists() and not champion_summary_path.is_file() and args.initial_work is not None:
        if not args.initial_work.is_dir():
            parser.error(f"--initial-work is not a directory: {args.initial_work}")
        _copy_work(args.initial_work, champion_dir)

    # Round 0: score the starting champion on the zero-shot Dev suite (or record
    # a clean 0/N baseline immediately when starting from an empty work/).
    if not champion_summary_path.is_file():
        if champion_dir.exists():
            print("=== Round 0: Zero-shot Dev baseline ===", flush=True)
            res_dir = _run_submit(args.sky_python, [
                "--prior-work", str(champion_dir),
                "--eval-suite", str(args.dev_split),
                "--eval-module", args.eval_module,
                "--budget", str(args.budget),
            ], args.dry_run)
            if args.dry_run:
                print("[dry-run] Stopping after printing Round 0 command.")
                return
            suite_dir = _latest_subdir(res_dir, "suite-")
            champion_summary = json.loads((suite_dir / "suite-summary.json").read_text())
            champion_summary_path.write_text(json.dumps(champion_summary, indent=2))
            _record_row(tsv_path, 0, "baseline", "-", "-", champion_summary, 0.0, "BASELINE", "initial champion")
        else:
            suite_name, dev_tasks = load_suite(args.dev_split)
            empty_eps = [
                {"garment": t["garment"], "kind": t["kind"], "seed": t["seed"],
                 "reason": "not_implemented", "steps": 0, "returncode": 0, "stdout": "", "stderr": ""}
                for t in dev_tasks
            ]
            champion_summary = summarize_suite(empty_eps, args.eval_module, suite_name)
            champion_summary_path.write_text(json.dumps(champion_summary, indent=2))
            _record_row(tsv_path, 0, "baseline", "-", "-", champion_summary, 0.0, "BASELINE", "empty work/ (from scratch)")
            print(f"=== Round 0: Starting from scratch (empty work/, baseline 0/{champion_summary['total']}) ===",
                  flush=True)
    else:
        champion_summary = json.loads(champion_summary_path.read_text())

    for round_idx in range(state["completed_rounds"] + 1, args.max_rounds + 1):
        if meets_target(champion_summary, args.target_rate, args.min_category_rate):
            print(f"Stopping: target reached ({champion_summary['rate']*100:.1f}% overall).", flush=True)
            break
        if state["plateau"] >= args.plateau_rounds:
            print(f"Stopping: {state['plateau']} consecutive rounds without improvement.", flush=True)
            break
        if state["total_cost_usd"] >= args.max_total_cost:
            print(f"Stopping: total spend ${state['total_cost_usd']:.2f} >= ${args.max_total_cost:.2f}.", flush=True)
            break

        pending = state.get("pending_eval")
        if pending and pending.get("round") == round_idx and Path(pending["practice_dir"]).is_dir():
            failure = actor_failure(Path(pending["practice_dir"]))
            if failure:
                # Its spend is already in total_cost_usd; practise this round again.
                print(f"Round {round_idx}: dropping pending practice {pending['practice_dir']} ({failure}).", flush=True)
                pending = state["pending_eval"] = None
                state_path.write_text(json.dumps(state, indent=2))
        if pending and pending.get("round") == round_idx and Path(pending["practice_dir"]).is_dir():
            practice_dir = Path(pending["practice_dir"])
            candidate_work = practice_dir / "work"
            round_cost = float(pending.get("round_cost", 0.0))
            target = pending.get("target") or {"kind": "all", "garment": "train_pool"}
            print(f"\n=== Round {round_idx}: Resuming Dev verifier for {practice_dir} ===", flush=True)
        else:
            lessons = lessons_path.read_text() if lessons_path.is_file() else ""
            dev_report_path = run_dir / f"round-{round_idx:02d}-dev-report.md"
            dev_report_path.write_text(render_dev_report(champion_summary, lessons))

            remaining_cap = max(1.0, min(args.max_cost_per_round, args.max_total_cost - state["total_cost_usd"]))
            if args.mode == "agent-driven":
                seed_base = 100 + ((round_idx - 1) * 100) % 800
                target = {"kind": "all", "garment": "train_pool"}
                print(
                    f"\n=== Round {round_idx}: Agent-driven multi-garment practice ({args.model}, "
                    f"cap=${remaining_cap:.2f}, seed_base={seed_base}) ===",
                    flush=True,
                )
                submit_args = [
                    "--train-split", str(args.train_split),
                    "--seed-base", str(seed_base),
                    "--episodes", str(args.episodes),
                    "--max-attempts-per-start", str(args.max_attempts_per_start),
                    "--budget", str(args.budget),
                    "--dev-report", str(dev_report_path),
                    "--harness", args.harness,
                    "--model", args.model,
                    "--reasoning-effort", args.reasoning_effort,
                    "--max-cost", f"{remaining_cap:.2f}",
                ]
                if args.harness_cmd:
                    submit_args += ["--harness-cmd", args.harness_cmd]
                if champion_dir.exists():
                    submit_args += ["--prior-work", str(champion_dir)]
                if args.env_file is not None:
                    submit_args += ["--env-file", str(args.env_file)]
            else:
                last_discarded = state.get("last_discarded_category")
                skip = {last_discarded} if last_discarded else None
                target = pick_next_target(
                    train_garments, champion_summary, round_idx, args.seeds_per_round,
                    skip_categories=skip,
                )
                print(
                    f"\n=== Round {round_idx}: Practice ({args.model}) on {target['garment']} ({target['kind']}) "
                    f"seeds={target['seeds'][0]}..{target['seeds'][-1]} ===",
                    flush=True,
                )
                submit_args = [
                    "--garment", target["garment"],
                    "--kind", target["kind"],
                    "--seeds", *[str(s) for s in target["seeds"]],
                    "--episodes", str(args.episodes),
                    "--max-attempts-per-start", str(args.max_attempts_per_start),
                    "--budget", str(args.budget),
                    "--dev-report", str(dev_report_path),
                    "--harness", args.harness,
                    "--model", args.model,
                    "--reasoning-effort", args.reasoning_effort,
                    "--max-cost", f"{remaining_cap:.2f}",
                ]
                if args.harness_cmd:
                    submit_args += ["--harness-cmd", args.harness_cmd]
                if champion_dir.exists():
                    submit_args += ["--prior-work", str(champion_dir)]
                if args.env_file is not None:
                    submit_args += ["--env-file", str(args.env_file)]
            practice_res = _run_submit(args.sky_python, submit_args, args.dry_run)
            if args.dry_run:
                print("[dry-run] Would next run zero-shot Dev verifier and KEEP/DISCARD.")
                return

            practice_dir = _latest_subdir(practice_res, "practice-")
            candidate_work = practice_dir / "work"
            round_cost = extract_round_cost(practice_dir)
            state["total_cost_usd"] = round(state["total_cost_usd"] + round_cost, 4)
            failure = actor_failure(practice_dir)
            if failure:
                # Never score a session the provider cut off: record the spend,
                # leave the round open, and stop so the cause can be fixed.
                state["pending_eval"] = None
                state_path.write_text(json.dumps(state, indent=2))
                raise SystemExit(
                    f"Round {round_idx} aborted before Dev eval: {failure}. "
                    f"Spend ${round_cost:.2f} recorded; rerun to repeat this round."
                )
            # Persist spend and pending candidate before launching Dev eval so an
            # interrupted Dev eval never loses spend accounting or re-runs practice.
            state["pending_eval"] = {
                "round": round_idx,
                "practice_dir": str(practice_dir),
                "round_cost": round_cost,
                "target": {"kind": target["kind"], "garment": target["garment"]},
            }
            state_path.write_text(json.dumps(state, indent=2))

        print(f"=== Round {round_idx}: Zero-shot Dev verifier ($0 LLM) ===", flush=True)
        eval_res = _run_submit(args.sky_python, [
            "--prior-work", str(candidate_work),
            "--eval-suite", str(args.dev_split),
            "--eval-module", args.eval_module,
            "--budget", str(args.budget),
        ], dry_run=False)
        suite_dir = _latest_subdir(eval_res, "suite-")
        candidate_summary = json.loads((suite_dir / "suite-summary.json").read_text())

        keep, reason = should_keep(candidate_summary, champion_summary, args.max_category_drop)
        decision = "KEEP" if keep else "DISCARD"
        if keep:
            _copy_work(candidate_work, champion_dir)
            champion_summary = candidate_summary
            champion_summary_path.write_text(json.dumps(champion_summary, indent=2))
            state["plateau"] = 0
            state["last_discarded_category"] = None
        else:
            state["plateau"] += 1
            state["last_discarded_category"] = target["kind"] if args.mode == "single-category" else None
            actor_summary = "(no summary)"
            for fname in ("agent-result.json", "consolidation-result.json"):
                res_file = practice_dir / fname
                if res_file.is_file():
                    summary_lines = [
                        ln.strip()
                        for ln in (json.loads(res_file.read_text()).get("text") or "").splitlines()
                        if ln.strip()
                    ]
                    if summary_lines:
                        actor_summary = " ".join(summary_lines[:2])[:280]
                        break
            guard_note = ""
            guard_file = practice_dir / "work-guard.json"
            if guard_file.is_file():
                g = json.loads(guard_file.read_text())
                if g.get("reverted"):
                    guard_note = f" [work-guard reverted untested edits to ep {g.get('restored_episode')}]"
            cat_str = ", ".join(f"{c}={format_cat_cell(candidate_summary, c)}" for c in CATEGORIES)
            with lessons_path.open("a", encoding="utf-8") as fh:
                fh.write(
                    f"- **Round {round_idx} DISCARDED** (`{target['kind']}`, {reason}; "
                    f"dev {candidate_summary['folded']}/{candidate_summary['total']} [{cat_str}]){guard_note}: {actor_summary}\n"
                )

        state["pending_eval"] = None
        state["completed_rounds"] = round_idx
        state_path.write_text(json.dumps(state, indent=2))
        _record_row(
            tsv_path, round_idx, args.model, target["kind"], target["garment"],
            candidate_summary, round_cost, decision, reason,
        )
        print(
            f"Round {round_idx} -> {decision} ({reason}) | "
            f"dev={candidate_summary['folded']}/{candidate_summary['total']} | "
            f"round_cost=${round_cost:.2f} | total_cost=${state['total_cost_usd']:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
