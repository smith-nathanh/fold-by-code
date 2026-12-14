"""Zero-shot multi-garment evaluation suite for a frozen work/ library module.

Orders tasks grouped by (garment, kind) and runs them inside a single Isaac Sim
process using LeHome's in-place ``env.switch_garment()`` (~5s per mesh swap vs
~2 min restart), with automatic restart-and-resume if Isaac ever exits early.
Executes a frozen Python module (e.g. ``work.fold``) with no LLM in the loop
and writes:

- ``suite-progress.json``: partial evaluator checkpoint while the suite is incomplete
- ``suite-summary.json``: final evaluator-side breakdown by category & garment
- ``dev-report.md``: sanitized report safe to hand to the next practice round
  (per-category pass rates, step counts, and module stdout/stderr summaries;
  never leaks garment filenames, Dev/Test seeds, poses, or scorer thresholds).
"""
from __future__ import annotations

import argparse
import base64
from collections import defaultdict, OrderedDict
import json
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import tempfile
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


def render_dev_output(summary: dict, sheets=None) -> str:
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
                diag = e.get("diagnostics")
                if diag and summary.get("suite") == "dev":
                    lines += ["Best simultaneous pass count: " + str(diag["best_passed"]),
                              "Stationary joint fraction (<0.001 rad per step): " + str(diag["stationary_fraction"]),
                              "Repeated command fraction: " + str(diag["hold_fraction"]),
                              "Mean / peak absolute joint tracking error (rad): "
                              + str(diag["tracking_mae_rad"]) + " / " + str(diag["tracking_peak_rad"]), ""]
                    if diag["scores"]:
                        lines.append("Score step | Passed | Distance ratios")
                        lines.append("---|---|---")
                        for score in diag["scores"]:
                            ratios = " ".join(f"{v:.3f}" for v in score["distances"])
                            lines.append(f'{score["scored_step"]} | {sum(score["passed"])} | {ratios}')
                        lines.append("")
                    if "instability" in diag:
                        lines.extend(["Last valid samples and invalid joint indices", "~~~json",
                                      json.dumps(diag["instability"]), "~~~", ""])
                    if sheets and e.get("sheet") and kind in CATEGORIES and label == "did not fold":
                        sheets.mkdir(parents=True, exist_ok=True)
                        name = f"{kind}-{idx}.jpg"
                        (sheets / name).write_bytes(base64.b64decode(e["sheet"], validate=True))
                        lines.extend([f"![Overhead frames](DEV_FRAMES/{name})", ""])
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

    marked = [e for e in summary.get("episodes", []) if e.get("pass_stage") in ("first", "recovery")]
    if marked:
        first = sum(e["pass_stage"] == "first" and e["reason"] == "success" for e in marked)
        recovery = [e for e in marked if e["pass_stage"] == "recovery"]
        recovered = sum(e["reason"] == "success" for e in recovery)
        lines += ["", f"Policy-marked trials: {len(marked)}/{summary['total']}. "
                  f"First-pass folds: {first}/{len(marked)}. "
                  f"Folds after starting recovery: {recovered}/{len(recovery)}."]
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


def _actor_command(actor_python: Path, workspace: Path, actor_user: str, url: str,
                   timeout: int) -> list[str]:
    """Create a new Linux mount, IPC and PID namespace for *each* policy invocation.

    Only expose the runtime and the staged read-only checkout. Binding the host
    root would also expose old Train and evaluation jobs owned by the same UID.
    Keep the bridge reachable via loopback. The launcher restricts actor ports.
    """
    # uv installs the base interpreter alongside the venv. Preserve its absolute
    # location for interpreter symlinks without mounting the rest of /var/tmp.
    venv = actor_python.absolute().parent.parent
    runtime = workspace.absolute().parent / "python"
    home = f"/home/{actor_user}"
    return [
        "sudo", "-n", "-u", actor_user, "-H", "env", "-i", "-C", "/",
        f"HOME={home}", f"USER={actor_user}", "TMPDIR=/tmp", f"LAUNDRY_URL={url}",
        "OPENBLAS_NUM_THREADS=1", f"PATH={venv}/bin:/usr/bin:/bin",
        "timeout", "-k", "10", str(timeout),
        "bwrap", "--die-with-parent", "--new-session", "--unshare-ipc", "--unshare-pid",
        "--proc", "/proc", "--dev", "/dev",
        "--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib",
        "--ro-bind-try", "/lib64", "/lib64", "--ro-bind", "/bin", "/bin",
        "--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache",
        "--tmpfs", "/tmp", "--tmpfs", "/var/tmp", "--tmpfs", home,
        "--ro-bind", str(venv), str(venv), "--ro-bind", str(runtime), str(runtime),
        "--ro-bind", str(workspace.absolute()), "/workspace",
        "--tmpfs", "/workspace/scratch", "--chdir", "/workspace",
        str(actor_python.absolute()), "-B",
    ]


def _run_module_cmd(actor_python: Path, workspace: Path, module: str, url: str,
                    actor_user: str | None, timeout: int = 450) -> tuple[int, str, str, str | None]:
    """Execute a single trial. The production launcher always supplies actor_user."""
    if actor_user:
        cmd = _actor_command(actor_python, workspace, actor_user, url, timeout)
        proc = subprocess.run([*cmd, "-m", module], stdin=subprocess.DEVNULL, capture_output=True, text=True)
        err = f"module timed out after {timeout}s" if proc.returncode == 124 else None
        return proc.returncode, _clip(proc.stdout), _clip(proc.stderr), err
    # Trusted local fixtures only. Give each invocation disposable state even on
    # machines without Linux namespaces. Never fall back here on a sandbox error.
    with tempfile.TemporaryDirectory(prefix="eval-trial-") as tmp:
        root = Path(tmp)
        trial = root / "workspace"

        def skip_private(folder, names):
            path = Path(folder)
            skipped = {".git", "__pycache__"}
            if path == workspace:
                skipped.add("scratch")
            if path == workspace / "work":
                skipped.add("logs")
            if any((path / name).is_symlink() for name in set(names) - skipped):
                raise ValueError("evaluation workspace cannot contain symbolic links")
            return skipped

        shutil.copytree(workspace, trial, ignore=skip_private)
        (trial / "scratch").mkdir()
        (root / "home").mkdir()
        (root / "tmp").mkdir()
        env = dict(PATH=os.defpath, HOME=str(root / "home"), TMPDIR=str(root / "tmp"),
                   LAUNDRY_URL=url, OPENBLAS_NUM_THREADS="1")
        try:
            proc = subprocess.run(
                [str(actor_python.absolute()), "-B", "-m", module], stdin=subprocess.DEVNULL,
                cwd=trial, env=env, capture_output=True, text=True, timeout=timeout,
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
                   on_episode=None, diagnostics=False) -> tuple[list[dict], bool]:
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
            tasks=tasks, max_attempts_per_start=1, pictures=diagnostics,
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
                    if obs.get("episode") != idx or (obs.get("done") and obs.get("reason") != "success"):
                        # A failed reset may return the previous episode's terminal
                        # state. This scheduled policy trial has not started.
                        print(f"  [{garment} seed={task['seed']}] no starting frame for "
                              f"episode {idx}: episode={obs.get('episode')} reason={obs.get('reason')}",
                              flush=True)
                        sim_exited_early = True
                        break
                    if obs.get("done"):
                        # The scorer can recognize an already-folded start before
                        # the policy has any action to take.
                        after = obs
                        rc, stdout, stderr, err = 0, "", "", None
                    else:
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
                    if str(reason).startswith("simulator_exited"):
                        print(f"  [{garment} seed={task['seed']}] {reason} during the trial; "
                              "will replay this start", flush=True)
                        sim_exited_early = True
                        break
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
                    if diagnostics:
                        rec["diagnostics"] = session.trace.summary()
                        markers = stdout.splitlines()
                        if "FOLD_PASS first" in markers and "characters omitted ..." not in stdout:
                            rec["pass_stage"] = "recovery" if "FOLD_PASS recovery" in markers else "first"
                        if reason != "success":
                            rec["sheet"] = session._record_trace(session.trace.sheet)
                    results.append(rec)
                    if on_episode:
                        on_episode(rec)
                    print(
                        f"  [{garment} seed={task['seed']}] reason={reason} steps={steps} "
                        f"rc={rc} ({rec['elapsed_s']}s)",
                        flush=True,
                    )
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


def _run_with_recovery(tasks, *, batch_directory, max_restarts, **batch_options):
    """Resume at the first unfinished task. Each start has its own restart limit."""
    completed = []
    run = 0
    restarts = 0
    while len(completed) < len(tasks):
        remaining = tasks[len(completed):]
        records, interrupted = run_task_batch(
            remaining, out_dir=batch_directory(run), **batch_options,
        )
        completed.extend(records)
        if len(completed) == len(tasks):
            break
        if records:
            restarts = 0
        next_task = tasks[len(completed)]
        placement = f"{next_task['garment']} seed={next_task['seed']}"
        if not interrupted:
            raise RuntimeError(f"Simulator batch ended without an outcome for {placement}")
        if restarts >= max_restarts:
            raise RuntimeError(f"Simulator could not finish {placement} after {restarts} restarts")
        restarts += 1
        run += 1
        print(f"Restarting simulator for {placement} ({restarts}/{max_restarts})", flush=True)
    return completed


def run_garment_group(garment: str, kind: str, tasks: list[dict], *,
                      module: str, budget: int, out_dir: Path,
                      actor_python: Path, workspace: Path,
                      actor_user: str | None = None,
                      port: int = 0,
                      module_timeout: int = 450,
                      sim_launcher: list[str] | None = None,
                      max_restarts: int = 3, on_episode=None, diagnostics=False) -> list[dict]:
    """Run a garment in its own simulator, recovering unfinished starts."""
    return _run_with_recovery(
        tasks, module=module, budget=budget, max_restarts=max_restarts,
        batch_directory=lambda run: out_dir if run == 0 else out_dir / f"restart-{run:02d}",
        actor_python=actor_python, workspace=workspace,
        actor_user=actor_user, port=port, module_timeout=module_timeout,
        sim_launcher=sim_launcher, on_episode=on_episode, diagnostics=diagnostics,
    )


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
                        help="max automatic Isaac restarts for the same unfinished start")
    args = parser.parse_args()
    if args.max_restarts < 0:
        parser.error("--max-restarts must be nonnegative")

    suite_name, tasks = load_suite(args.suite)
    groups = group_tasks_by_garment(tasks)
    ordered_tasks = [task for _, group_tasks in groups for task in group_tasks]
    args.output.mkdir(parents=True, exist_ok=True)
    all_episodes: list[dict] = []

    progress_file = args.output / "suite-progress.json"
    summary_file = args.output / "suite-summary.json"
    if progress_file.exists() or summary_file.exists():
        parser.error(f"{args.output} already contains evaluation results; use a fresh output directory")

    def write_json(path, data):
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, indent=2))
        temporary.replace(path)

    def checkpoint(error=None):
        progress = summarize_suite(all_episodes, args.module, suite_name)
        progress.update(status="incomplete", scheduled=len(ordered_tasks), action_budget=args.budget)
        if error is not None:
            progress["error"] = str(error)
        write_json(progress_file, progress)

    def record(rec):
        all_episodes.append(rec)
        checkpoint()

    print(
        f"Running zero-shot suite '{suite_name}' ({len(ordered_tasks)} episodes across {len(groups)} garments, "
        f"mode={'restart-per-garment' if args.restart_per_garment else 'single-sim-switch'}) with {args.module}",
        flush=True,
    )
    checkpoint()
    if args.actor_user:
        # A missing mount or broken runtime is an infrastructure failure. Catch
        # it before launching Isaac or recording an entire suite of false misses.
        cmd = _actor_command(args.actor_python, args.workspace, args.actor_user, "", 30)
        probe = """
import numpy, PIL, foldkit, os
from pathlib import Path
for parent in [Path('scratch'), Path.home(), Path('/tmp'), Path('/var/tmp')]:
    (parent / 'eval-probe').touch(exist_ok=False)
if not Path('work').is_dir() or not os.statvfs('work').f_flag & os.ST_RDONLY:
    raise RuntimeError("evaluation policy must be mounted read-only")
"""
        subprocess.run([*cmd, "-c", probe], stdin=subprocess.DEVNULL, check=True)
    options = dict(module=args.module, budget=args.budget, actor_python=args.actor_python,
                   workspace=args.workspace, actor_user=args.actor_user, port=args.port,
                   module_timeout=args.module_timeout, max_restarts=args.max_restarts,
                   on_episode=record, diagnostics=suite_name == "dev")
    try:
        if args.restart_per_garment:
            for g_idx, ((garment, kind), group_tasks) in enumerate(groups):
                print(f"Group {g_idx + 1}/{len(groups)}: {garment} ({kind}), {len(group_tasks)} episodes", flush=True)
                run_garment_group(garment, kind, group_tasks, out_dir=args.output / f"{g_idx:02d}-{garment}",
                                  **options)
        else:
            _run_with_recovery(ordered_tasks, batch_directory=lambda run: args.output / f"sim-run-{run:02d}",
                               **options)
    except RuntimeError as exc:
        checkpoint(exc)
        raise SystemExit(f"Suite incomplete ({len(all_episodes)}/{len(ordered_tasks)}): {exc}") from exc

    summary = summarize_suite(all_episodes, args.module, suite_name)
    summary["action_budget"] = args.budget
    (args.output / "dev-report.md").write_text(render_dev_report(summary))
    (args.output / "dev-output.md").write_text(render_dev_output(summary, args.output / "DEV_FRAMES"))
    write_json(summary_file, summary)
    progress_file.unlink()
    print(f"Suite '{suite_name}' complete: {summary['folded']}/{summary['total']} folded "
          f"({summary['rate'] * 100:.1f}%)", flush=True)


if __name__ == "__main__":
    main()
