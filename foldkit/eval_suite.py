"""Zero-shot multi-garment evaluation suite for a frozen work/ library module.

Orders tasks grouped by (garment, kind) and runs them inside a single Isaac Sim
process using LeHome's in-place ``env.switch_garment()`` (~5s per mesh swap vs
~2 min restart), with automatic restart-and-resume if Isaac ever exits early.
Executes a frozen Python module (e.g. ``work.fold``) with no LLM in the loop
and writes:

- ``suite-summary.json``: full evaluator-side breakdown by category & garment
- ``dev-report.md``: sanitized report safe to hand to the next practice round
  (per-category pass rates, step counts, and module stdout/stderr summaries;
  never leaks garment filenames, Dev/Test seeds, poses, or scorer thresholds).
"""
from __future__ import annotations

import argparse
from collections import defaultdict, OrderedDict
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
from threading import Thread
import time

from .bridge import Session, server_for
from .client import Robot

CATEGORIES = ("pant_short", "pant_long", "top_short", "top_long")


def load_suite(path: Path) -> tuple[str, list[dict]]:
    """Load a suite manifest JSON (either a list of tasks or {name, tasks})."""
    raw = json.loads(Path(path).read_text())
    if isinstance(raw, list):
        name, tasks = Path(path).stem, raw
    elif isinstance(raw, dict) and isinstance(raw.get("tasks"), list):
        name, tasks = str(raw.get("name") or Path(path).stem), raw["tasks"]
    else:
        raise ValueError("suite manifest must be a JSON list or {name, tasks} object")
    if not tasks:
        raise ValueError("suite manifest has no tasks")
    normalized = []
    for entry in tasks:
        item = {
            "garment": str(entry["garment"]),
            "kind": str(entry["kind"]),
            "seed": int(entry.get("seed", 0)),
        }
        if entry.get("pose") is not None:
            item["pose"] = [float(x) for x in entry["pose"]]
        else:
            item["reseed_garment_rng"] = True
        normalized.append(item)
    return name, normalized


def group_tasks_by_garment(tasks: list[dict]) -> list[tuple[tuple[str, str], list[dict]]]:
    """Group tasks by (garment, kind), preserving first-seen order."""
    groups: OrderedDict[tuple[str, str], list[dict]] = OrderedDict()
    for task in tasks:
        key = (task["garment"], task["kind"])
        groups.setdefault(key, []).append(task)
    return list(groups.items())


def summarize_suite(episodes: list[dict], module: str, suite_name: str = "") -> dict:
    """Compute scalar and per-category/per-garment metrics from episode records."""
    total = len(episodes)
    folded_steps = [e["steps"] for e in episodes if e.get("reason") == "success" and e.get("steps") is not None]
    folded = sum(1 for e in episodes if e.get("reason") == "success")
    unstable = sum(1 for e in episodes if e.get("reason") == "simulator_unstable")
    errors = sum(1 for e in episodes if e.get("returncode", 0) != 0 or e.get("error"))

    by_category: dict[str, dict] = {}
    seen_cats = [c for c in CATEGORIES if any(e.get("kind") == c for e in episodes)]
    for e in episodes:
        if e.get("kind") not in seen_cats:
            seen_cats.append(e.get("kind"))
    for kind in seen_cats:
        rows = [e for e in episodes if e.get("kind") == kind]
        c_folded = sum(1 for e in rows if e.get("reason") == "success")
        c_steps = [e["steps"] for e in rows if e.get("reason") == "success" and e.get("steps") is not None]
        by_category[kind] = {
            "folded": c_folded,
            "total": len(rows),
            "rate": round(c_folded / len(rows), 4) if rows else 0.0,
            "median_steps": round(float(statistics.median(c_steps)), 1) if c_steps else None,
            "unstable": sum(1 for e in rows if e.get("reason") == "simulator_unstable"),
            "errors": sum(1 for e in rows if e.get("returncode", 0) != 0 or e.get("error")),
        }

    by_garment: dict[str, dict] = {}
    for e in episodes:
        g = e.get("garment", "unknown")
        slot = by_garment.setdefault(g, {"kind": e.get("kind"), "folded": 0, "total": 0})
        slot["total"] += 1
        if e.get("reason") == "success":
            slot["folded"] += 1
    for slot in by_garment.values():
        slot["rate"] = round(slot["folded"] / slot["total"], 4) if slot["total"] else 0.0

    return {
        "suite": suite_name,
        "module": module,
        "total": total,
        "folded": folded,
        "rate": round(folded / total, 4) if total else 0.0,
        "median_steps_folded": round(float(statistics.median(folded_steps)), 1) if folded_steps else None,
        "unstable": unstable,
        "errors": errors,
        "by_category": by_category,
        "by_garment": by_garment,
        "episodes": episodes,
    }


# The competition's conditions per category, in scorer order: landmark pair and the
# side of the threshold that passes. TASK.md ("What the scorer tests") has the same table.
CONDITIONS = {
    "top_long": [("p0–p4", "≤"), ("p2–p3", "≤"), ("p1–p5", "≤"), ("p0–p1", "≥"), ("p4–p5", "≥")],
    "top_short": [("p0–p4", "≤"), ("p2–p3", "≤"), ("p1–p5", "≤"), ("p0–p1", "≥"), ("p4–p5", "≥")],
    "pant_short": [("p0–p1", "≤"), ("p4–p5", "≤"), ("p0–p4", "≥"), ("p1–p5", "≥")],
    "pant_long": [("p0–p4", "≤"), ("p0–p2", "≥"), ("p1–p3", "≥"), ("p1–p5", "≤")],
}


def _last_checks_table(kind: str, trials: list[tuple[int, dict]]) -> list[str]:
    """Show last available readings and count misses among trials with that measurement."""
    conditions = CONDITIONS.get(kind, [])
    head = ["Trial", "Ended", "End step", "Scored step"] + [f"{i}: {pair} {side} 1" for i, (pair, side) in enumerate(conditions, 1)]
    rows = ["| " + " | ".join(head) + " |", "|" + "---|" * 4 + "---:|" * len(conditions)]
    missed = [0] * len(conditions)
    measured = [0] * len(conditions)
    for idx, e in trials:
        checks = e.get("checks") or {}
        scored_step = checks.get("scored_step")
        end_step = e.get("steps")
        cells = [str(idx), f"`{e.get('reason') or 'unknown'}`",
                 str(end_step) if end_step is not None else "–",
                 str(scored_step) if scored_step is not None else "–"]
        for i in range(len(conditions)):
            try:
                value, ok = checks["distances"][i], checks["passed"][i]
                formatted = f"{value:.2f}"
            except (KeyError, IndexError, TypeError):
                cells.append("–")
                continue
            if ok is None:
                cells.append("–")
                continue
            measured[i] += 1
            missed[i] += not ok
            cells.append(formatted if ok else f"**{formatted} missed**")
        rows.append("| " + " | ".join(cells) + " |")
    if any(measured):
        totals = [f"{m} of {n}" if n else "–" for m, n in zip(missed, measured)]
        rows.append("| **Missed at last check** | | | | " + " | ".join(totals) + " |")
    return rows


def failure_table(kind: str, fails: list[dict]) -> list[str]:
    # Preserve DEV_OUTPUT.md trial numbers when grouping by termination reason.
    numbered = list(enumerate(fails, 1))
    at_budget = [(i, e) for i, e in numbered if e.get("reason") == "budget"]
    early = [(i, e) for i, e in numbered if e.get("reason") != "budget"]
    lines = []
    for title, group in (("Reached the step budget", at_budget), ("Interrupted or stopped early", early)):
        if group:
            lines += [f"#### {title}", "", *_last_checks_table(kind, group), ""]
    return lines


def _start_outcomes(summary: dict) -> dict:
    """Index unique evaluator-side placements. Ambiguous or unrun starts have no outcome."""
    outcomes = {}
    for e in summary.get("episodes") or []:
        if not e.get("garment") or not e.get("kind"):
            continue
        # The evaluator records pose=None for a seeded placement. A summary
        # which omitted placement mode entirely could also have used a fixed pose.
        if "pose" not in e and not e.get("reseed_garment_rng"):
            continue
        pose = e.get("pose")
        if pose is None and e.get("seed") is None:
            continue
        # An explicit placement overrides the random seed at simulator reset.
        placement = ("pose", tuple(pose)) if pose is not None else ("seed", e["seed"])
        key = (e["kind"], e["garment"], placement)
        if key in outcomes or e.get("reason") not in ("success", "budget", "not_folded", "simulator_unstable"):
            outcomes[key] = None
        elif (e.get("error") or "").startswith("start/reset failed"):
            outcomes[key] = None
        else:
            outcomes[key] = e["reason"] == "success"
    return outcomes


def _paired_outcome_table(summary: dict, previous: dict) -> list[str]:
    before, after = _start_outcomes(previous), _start_outcomes(summary)
    pairs = defaultdict(list)
    for start in before.keys() & after.keys():
        old, new = before[start], after[start]
        if old is not None and new is not None:
            pairs[start[0]].append((old, new))
    lines = ["", "## Changes on the same Dev starts since the preceding evaluation", ""]
    if not pairs:
        return lines + ["The two summaries have no uniquely matched starts with recorded folding outcomes."]
    lines += ["Counts include starts with one recorded folding outcome in each evaluation.",
              "", "| Category | Matched starts | Folded → did not fold | Did not fold → folded |",
              "|---|---:|---:|---:|"]
    for kind in summary["by_category"]:
        outcomes = pairs[kind]
        lines.append(f"| `{kind}` | {len(outcomes)} | {outcomes.count((True, False))} | "
                     f"{outcomes.count((False, True))} |")
    return lines


def failure_logs(fails: list[dict]) -> list[str]:
    """What each failed trial's own process last printed, or its error."""
    lines = []
    for idx, e in enumerate(fails, 1):
        if e.get("returncode", 0) != 0 and (e.get("stderr") or "").strip():
            lines.append(f"- Trial {idx} exited with code {e.get('returncode')}: "
                         + e["stderr"].strip().splitlines()[-1][:180])
        elif (e.get("stdout") or "").strip():
            out = [ln.strip() for ln in e["stdout"].strip().splitlines() if ln.strip()]
            lines.append(f"- Trial {idx}: " + " ; ".join(out[-2:])[:180])
        elif e.get("error"):
            lines.append(f"- Trial {idx}: {e['error']}")
    return lines


def render_dev_output(summary: dict) -> str:
    """Everything each Dev trial's own process printed, for the next Researcher.

    Trials are grouped by category and outcome; failed trials carry the same
    numbers as the tables in the Dev report. No garment names, seeds or order.
    """
    lines = [f"# What `python -m {summary['module']}` printed in each validation trial", "",
             "The complete stdout and stderr of your own program, one block per trial. Failed trials have "
             "the same numbers as the tables in DEV_REPORT.md; folded trials are numbered separately. "
             "Trial numbers carry no garment or start identity.", ""]
    for kind in summary.get("by_category", {}):
        eps = [e for e in summary.get("episodes", []) if e.get("kind") == kind]
        for label, group in (("did not fold", [e for e in eps if e.get("reason") != "success"]),
                             ("folded", [e for e in eps if e.get("reason") == "success"])):
            for idx, e in enumerate(group, 1):
                lines += [f"## `{kind}` trial {idx} that {label}: `{e.get('reason')}` at step {e.get('steps')}", ""]
                for name in ("stdout", "stderr"):
                    text = (e.get(name) or "").strip("\n")
                    if text:
                        lines += [f"{name}:", "", "```", text, "```", ""]
                if e.get("error"):
                    lines += [f"harness: {e['error']}", ""]
                if not ((e.get("stdout") or "").strip() or (e.get("stderr") or "").strip() or e.get("error")):
                    lines += ["(printed nothing)", ""]
    return "\n".join(lines).rstrip() + "\n"


MAX_OUTPUT = 20_000


def _clip(text: str) -> str:
    """Keep a trial's whole output; only a runaway one loses its middle."""
    if len(text) <= MAX_OUTPUT:
        return text
    half = MAX_OUTPUT // 2
    return text[:half] + f"\n... {len(text) - MAX_OUTPUT} characters omitted ...\n" + text[-half:]


def render_dev_report(summary: dict, previous: dict | None = None) -> str:
    """Render a sanitized Dev validation report safe to share with the next Researcher.

    Deliberately omits garment filenames, Dev seeds/poses, and scorer internals.
    """
    med = summary.get("median_steps_folded")
    med_str = f"{med:.0f}" if med is not None else "n/a"
    lines = [
        f"# Zero-Shot Validation Report (`python -m {summary['module']}`)",
        "",
        f"- **Overall:** {summary['folded']}/{summary['total']} folded ({summary['rate'] * 100:.1f}%)",
        f"- **Median steps on folds:** {med_str}",
        f"- **Simulator unstable:** {summary['unstable']} | **Module errors:** {summary['errors']}",
        "",
        "## By garment category",
        "",
        "| Category | Folded | Rate | Median steps | Unstable | Errors |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for kind, stats in summary.get("by_category", {}).items():
        c_med = f"{stats['median_steps']:.0f}" if stats["median_steps"] is not None else "–"
        lines.append(
            f"| `{kind}` | {stats['folded']}/{stats['total']} | {stats['rate'] * 100:.1f}% | "
            f"{c_med} | {stats['unstable']} | {stats['errors']} |"
        )

    if previous is not None:
        lines += _paired_outcome_table(summary, previous)
    lines += ["", "## Trials that did not fold", "",
              "Trial numbers carry no garment or start identity. The numbered columns follow the conditions "
              "in TASK.md and give distance divided by threshold. The ≤ or ≥ sign in each header "
              "shows which side of 1 passes. The scored step tells you when those "
              "conditions were measured. On an interrupted trial, this can be before the move that stopped "
              "the trial. A dash means the measurement or step was unavailable.", ""]
    any_fail = False
    for kind, stats in summary.get("by_category", {}).items():
        fails = [e for e in summary.get("episodes", [])
                 if e.get("kind") == kind and e.get("reason") != "success"]
        if not fails:
            continue
        any_fail = True
        lines += [f"### `{kind}`: {len(fails)} of {stats['total']} trials did not fold", ""]
        lines += failure_table(kind, fails)
        logs = failure_logs(fails)
        if logs:
            lines += ["", "Last lines each trial's `work.fold` printed (everything it printed is in "
                      "DEV_OUTPUT.md under the same trial numbers):"] + logs
        lines.append("")
    if not any_fail:
        message = ("Every trial folded." if summary["total"] and summary["folded"] == summary["total"]
                   else "There are no recorded per-trial failure details in this summary.")
        lines += [message, ""]

    return "\n".join(lines).rstrip() + "\n"


def _run_module_cmd(actor_python: Path, workspace: Path, module: str, url: str,
                    actor_user: str | None, timeout: int = 450) -> tuple[int, str, str, str | None]:
    """Run ``python -m <module>`` with a timeout that cleanly kills child processes.

    When running under ``sudo -u <actor_user>``, ``timeout -k 10`` runs *inside*
    the target user so it can signal Python directly (avoiding EPERM from
    trying to SIGKILL setuid-root ``sudo``).
    """
    env_pairs = [
        f"LAUNDRY_URL={url}",
        "OPENBLAS_NUM_THREADS=1",
        f"PATH={actor_python.parent}:/usr/bin:/bin",
    ]
    if actor_user:
        cmd = [
            "sudo", "-u", actor_user, "-H", "env", "-i", "-C", str(workspace),
            f"HOME=/home/{actor_user}", f"USER={actor_user}", *env_pairs,
            "timeout", "-k", "10", str(timeout),
            str(actor_python), "-m", module,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        err = f"module timed out after {timeout}s" if proc.returncode == 124 else None
        return proc.returncode, _clip(proc.stdout), _clip(proc.stderr), err
    env = dict(os.environ, LAUNDRY_URL=url, OPENBLAS_NUM_THREADS="1")
    try:
        proc = subprocess.run(
            [str(actor_python), "-m", module],
            cwd=str(workspace), env=env, capture_output=True, text=True, timeout=timeout,
        )
        return proc.returncode, _clip(proc.stdout), _clip(proc.stderr), None
    except subprocess.TimeoutExpired as exc:
        return -1, "", "", f"module timed out after {exc.timeout}s"


def run_task_batch(tasks: list[dict], *,
                   module: str, budget: int, out_dir: Path,
                   actor_python: Path, workspace: Path,
                   actor_user: str | None = None,
                   port: int = 0,
                   module_timeout: int = 450,
                   reset_timeout: int = 120,
                   sim_launcher: list[str] | None = None,
                   on_episode=None) -> tuple[list[dict], bool]:
    """Run an ordered batch of (possibly multi-garment) tasks against one Isaac process.

    LeHome's remote_loop switches garments in place via env.switch_garment().
    Returns (completed_records, sim_exited_early).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    sim_exited_early = False
    first = tasks[0]
    with (out_dir / "episode.jsonl").open("x") as log, (out_dir / "sim.log").open("x") as sim_log:
        session = Session(
            first["garment"], first["kind"], first["seed"], budget, log,
            timeout=300, reset_timeout=reset_timeout,
            episodes=len(tasks), frames=out_dir / "frames",
            frame_every=2, encode_video=True,
            tasks=tasks, max_attempts_per_start=1,
        )
        with server_for(session, port) as server:
            url = f"http://127.0.0.1:{server.server_port}"
            env = dict(os.environ, LAUNDRY_SIM_URL=server.simulator_url)
            sim_cmd = sim_launcher or ["bash", "scripts/run-agent-sim.sh"]
            sim = subprocess.Popen(
                sim_cmd, env=env, stdout=sim_log, stderr=subprocess.STDOUT,
                start_new_session=True,
            )

            def watch_sim():
                rc = sim.wait()
                with session.changed:
                    session.finish("simulator_exited" if rc == 0 else f"simulator_exited_{rc}")

            listener = Thread(target=server.serve_forever)
            watcher = Thread(target=watch_sim)
            listener.start()
            watcher.start()
            robot = Robot(url)
            try:
                for idx, task in enumerate(tasks):
                    garment, kind = task["garment"], task["kind"]
                    t0 = time.time()
                    try:
                        obs = robot.reset() if idx > 0 else robot.observe()
                    except (RuntimeError, TimeoutError) as exc:
                        sim_exited_early = True
                        print(f"  [{garment} seed={task['seed']}] sim stopped early: {exc}", flush=True)
                        break
                    if obs.get("done"):
                        reason = obs.get("reason") or "unknown"
                        if str(reason).startswith("simulator_exited"):
                            sim_exited_early = True
                            print(f"  [{garment} seed={task['seed']}] {reason}; will resume remaining tasks",
                                  flush=True)
                            break
                        rec = {
                            "garment": garment, "kind": kind, "seed": task["seed"],
                            "pose": task.get("pose"), "episode_in_batch": idx,
                            "returncode": -1, "done": True,
                            "reason": reason, "error": f"start/reset failed: {reason}",
                            "steps": obs.get("targets_issued", 0),
                            "elapsed_s": round(time.time() - t0, 1),
                            "stdout": "", "stderr": "",
                        }
                        results.append(rec)
                        if on_episode:
                            on_episode(rec)
                        if obs.get("episodes_left", 0) == 0:
                            break
                        continue
                    with session.changed:
                        session.actor_reset_allowed = False
                    try:
                        rc, stdout, stderr, err = _run_module_cmd(
                            actor_python, workspace, module, url, actor_user, timeout=module_timeout
                        )
                    finally:
                        with session.changed:
                            session.actor_reset_allowed = True
                    try:
                        after = robot.observe()
                    except (RuntimeError, TimeoutError) as exc:
                        sim_exited_early = True
                        print(f"  [{garment} seed={task['seed']}] post-episode observe failed: {exc}", flush=True)
                        break
                    done = bool(after.get("done"))
                    reason = after.get("reason") if done else "not_folded"
                    with session.changed:
                        # An ended episode has moved its last reading to final_checks.
                        checks = session.final_checks if done else session.checks
                    steps = after.get("targets_issued") if done else after.get("step")
                    rec = {
                        "garment": garment, "kind": kind, "seed": task["seed"],
                        "pose": task.get("pose"), "episode_in_batch": idx,
                        "returncode": rc, "done": done, "reason": reason,
                        "steps": steps, "elapsed_s": round(time.time() - t0, 1),
                        "stdout": stdout, "stderr": stderr,
                    }
                    if err:
                        rec["error"] = err
                    if checks and reason != "success":
                        rec["checks"] = checks
                    results.append(rec)
                    if on_episode:
                        on_episode(rec)
                    print(
                        f"  [{garment} seed={task['seed']}] reason={reason} steps={steps} "
                        f"rc={rc} ({rec['elapsed_s']}s)",
                        flush=True,
                    )
                    if str(reason).startswith("simulator_exited"):
                        sim_exited_early = True
                        break
            finally:
                with session.changed:
                    session.finish("suite_batch_complete")
                if sim.poll() is None:
                    try:
                        os.killpg(sim.pid, signal.SIGTERM)
                    except OSError:
                        sim.terminate()
                    try:
                        sim.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(sim.pid, signal.SIGKILL)
                        except OSError:
                            sim.kill()
                        sim.wait(timeout=5)
                watcher.join(timeout=10)
                server.shutdown()
                listener.join(timeout=10)
                session.wait_for_encoders(timeout=60)
    return results, sim_exited_early


def run_garment_group(garment: str, kind: str, tasks: list[dict], *,
                      module: str, budget: int, out_dir: Path,
                      actor_python: Path, workspace: Path,
                      actor_user: str | None = None,
                      port: int = 0,
                      module_timeout: int = 450,
                      sim_launcher: list[str] | None = None) -> list[dict]:
    """Run all episodes for one (garment, kind) group against one Isaac process."""
    results, _ = run_task_batch(
        tasks, module=module, budget=budget, out_dir=out_dir,
        actor_python=actor_python, workspace=workspace,
        actor_user=actor_user, port=port, module_timeout=module_timeout,
        sim_launcher=sim_launcher,
    )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True, help="JSON suite manifest")
    parser.add_argument("--module", required=True, help="Python module to run zero-shot (e.g. work.fold)")
    parser.add_argument("--workspace", type=Path, required=True, help="Prepared actor workspace containing work/")
    parser.add_argument("--actor-python", type=Path, required=True, help="Python interpreter for actor module")
    parser.add_argument("--actor-user", default=None, help="Optional Unix user (e.g. laundryactor) for isolation")
    parser.add_argument("--port", type=int, default=8765,
                        help="bridge localhost port (must match laundryactor iptables rule, default 8765)")
    parser.add_argument("--module-timeout", type=int, default=450,
                        help="per-episode timeout in seconds for the evaluated Python module")
    parser.add_argument("--budget", type=int, default=600)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--restart-per-garment", action="store_true",
                        help="launch a fresh Isaac process per garment instead of using env.switch_garment()")
    parser.add_argument("--max-restarts", type=int, default=3,
                        help="max automatic Isaac restarts if simulator exits mid-suite")
    args = parser.parse_args()

    suite_name, tasks = load_suite(args.suite)
    groups = group_tasks_by_garment(tasks)
    ordered_tasks = [task for _, group_tasks in groups for task in group_tasks]
    args.output.mkdir(parents=True, exist_ok=True)
    all_episodes: list[dict] = []

    def checkpoint(_rec=None):
        summary = summarize_suite(all_episodes, args.module, suite_name)
        (args.output / "suite-summary.json").write_text(json.dumps(summary, indent=2))
        (args.output / "dev-report.md").write_text(render_dev_report(summary))
        (args.output / "dev-output.md").write_text(render_dev_output(summary))

    print(
        f"Running zero-shot suite '{suite_name}' ({len(ordered_tasks)} episodes across {len(groups)} garments, "
        f"mode={'restart-per-garment' if args.restart_per_garment else 'single-sim-switch'}) with {args.module}",
        flush=True,
    )
    if args.restart_per_garment:
        for g_idx, ((garment, kind), group_tasks) in enumerate(groups):
            print(f"Group {g_idx + 1}/{len(groups)}: {garment} ({kind}), {len(group_tasks)} episodes", flush=True)
            group_dir = args.output / f"{g_idx:02d}-{garment}"
            group_results = run_garment_group(
                garment, kind, group_tasks,
                module=args.module, budget=args.budget, out_dir=group_dir,
                actor_python=args.actor_python, workspace=args.workspace,
                actor_user=args.actor_user, port=args.port,
                module_timeout=args.module_timeout,
            )
            all_episodes.extend(group_results)
            checkpoint()
    else:
        cursor = 0
        restarts = 0
        while cursor < len(ordered_tasks):
            remaining = ordered_tasks[cursor:]
            batch_dir = args.output / f"sim-run-{restarts:02d}"
            print(
                f"Sim run {restarts}: {len(remaining)} remaining episodes "
                f"(starting with {remaining[0]['garment']} seed={remaining[0]['seed']})",
                flush=True,
            )
            batch_results, exited_early = run_task_batch(
                remaining,
                module=args.module, budget=args.budget, out_dir=batch_dir,
                actor_python=args.actor_python, workspace=args.workspace,
                actor_user=args.actor_user, port=args.port,
                module_timeout=args.module_timeout,
                on_episode=lambda rec: (all_episodes.append(rec), checkpoint()),
            )
            cursor += len(batch_results)
            if cursor >= len(ordered_tasks):
                break
            if exited_early and restarts < args.max_restarts:
                restarts += 1
                print(f"Simulator exited early at {cursor}/{len(ordered_tasks)}; restarting ({restarts}/{args.max_restarts})",
                      flush=True)
                continue
            # Record remaining tasks as unrun if restarts exhausted.
            for task in ordered_tasks[cursor:]:
                all_episodes.append({
                    "garment": task["garment"], "kind": task["kind"], "seed": task["seed"],
                    "pose": task.get("pose"), "returncode": -1, "done": True,
                    "reason": "simulator_exited", "error": "max_restarts exhausted",
                    "steps": 0, "elapsed_s": 0.0, "stdout": "", "stderr": "",
                })
            break

    checkpoint()
    summary = summarize_suite(all_episodes, args.module, suite_name)
    print(f"Suite '{suite_name}' complete: {summary['folded']}/{summary['total']} folded "
          f"({summary['rate'] * 100:.1f}%)", flush=True)


if __name__ == "__main__":
    main()
