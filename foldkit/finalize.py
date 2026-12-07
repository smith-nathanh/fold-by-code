"""Scripted end-of-session hygiene for work/, run as the actor's own user.

Replaces the routine half of the LLM consolidation turn at no model cost:
it writes the bridge's authoritative per-episode log into work/, keeps the
text logs from scratch/ (which is not carried over), runs the library's
offline test and an import check with the bridge unreachable, and commits
whatever is in work/ so the evaluated tree is never an uncommitted one.
It never edits control code; the work guard still decides what is verified.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

EPISODE_COLUMNS = ("episode", "category", "garment_index", "start_index", "start_attempt",
                   "steps", "reason", "code", "checks_passed", "demo")
LOG_SUFFIXES = (".log", ".txt")
MAX_LOG_BYTES = 256 * 1024
MAX_LOGS_TOTAL_BYTES = 2 * 1024 * 1024
DEAD_BRIDGE = "http://127.0.0.1:9"  # discard port: checks must not reach the simulator


def write_episode_log(rows: list[dict], dest: Path) -> None:
    """Tab-separated table of finished episodes exactly as the bridge recorded them."""
    lines = ["\t".join(EPISODE_COLUMNS)]
    for row in rows:
        cells = []
        for c in EPISODE_COLUMNS:
            value = row.get(c)
            if c == "checks_passed" and value is not None:
                value = "".join("1" if flag else "0" for flag in value)  # one digit per scorer condition
            cells.append("" if value is None else str(value))
        lines.append("\t".join(cells))
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines) + "\n")


def copy_scratch_logs(scratch: Path, dest: Path) -> list[str]:
    """Copy small text logs out of scratch/, keeping their relative paths."""
    copied, total = [], 0
    if not scratch.is_dir():
        return copied
    for dirpath, dirnames, filenames in os.walk(scratch, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if not (Path(dirpath) / d).is_symlink())
        for name in sorted(filenames):
            src = Path(dirpath) / name
            if src.suffix not in LOG_SUFFIXES or src.is_symlink() or not src.is_file():
                continue
            size = src.stat().st_size
            if size == 0 or size > MAX_LOG_BYTES or total + size > MAX_LOGS_TOTAL_BYTES:
                continue
            rel = src.relative_to(scratch)
            target = dest / rel
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, target)
            except OSError:
                continue  # an unreadable log must not stop the hand-over
            total += size
            copied.append(rel.as_posix())
    return copied


def _run(cmd: list[str], cwd: Path, timeout: float, wrap=None) -> dict:
    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", str(cwd)),
        "LAUNDRY_URL": DEAD_BRIDGE,
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    full = wrap(cmd) if wrap else cmd
    try:
        proc = subprocess.run(full, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
        tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-15:])
        return {"cmd": "python " + " ".join(cmd[1:]), "returncode": proc.returncode, "tail": tail}
    except subprocess.TimeoutExpired:
        return {"cmd": "python " + " ".join(cmd[1:]), "returncode": None, "tail": f"timed out after {timeout:.0f}s"}
    except OSError as exc:
        return {"cmd": "python " + " ".join(cmd[1:]), "returncode": None, "tail": repr(exc)}


def scorer_feedback_uses(work: Path) -> list[str]:
    """Control files that mention the practice-only fold_checks key.

    Evaluation never provides it, so library code that reads it folds differently
    (or crashes) when graded.
    """
    hits = []
    for path in sorted(work.rglob("*.py")):
        rel = path.relative_to(work)
        if (path.is_symlink() or rel.parts[0] in (".git", "tests", "fixtures", "logs")
                or rel.name.startswith("test_") or rel.name.endswith("_test.py")):
            continue
        try:
            if "fold_checks" in path.read_text(errors="replace"):
                hits.append(rel.as_posix())
        except OSError:
            continue
    return hits


SCAN = "(scan) control code must not read practice-only fold_checks"


def scan_check(work: Path) -> dict:
    uses = scorer_feedback_uses(work)
    return {"cmd": SCAN, "returncode": 1 if uses else 0,
            "tail": ("found in: " + ", ".join(uses)) if uses else "none"}


def run_checks(workspace: Path, *, timeout: float = 240, wrap=None) -> list[dict]:
    """Import work.fold and run the library's own offline test, if it has one."""
    work = workspace / "work"
    checks = [_run([sys.executable, "-c", "import work.fold"], workspace, 60, wrap)]
    checks.append(scan_check(work))
    if (work / "test_offline.py").is_file():
        checks.append(_run([sys.executable, "-m", "work.test_offline"], workspace, timeout, wrap))
    elif (work / "tests").is_dir():
        checks.append(_run([sys.executable, "-m", "unittest", "discover", "-s", "work/tests", "-t", "."],
                           workspace, timeout, wrap))
    return checks


def commit_work(work: Path, message: str) -> dict:
    """Commit everything in work/; a no-op when the tree is already clean."""
    if not (work / ".git").exists():
        return {"committed": False, "reason": "work/ is not a git repository"}
    git = ["git", "-c", "user.name=foldkit-finalize", "-c", "user.email=foldkit-finalize@local",
           "-C", str(work)]
    try:
        subprocess.run([*git, "add", "-A"], check=True, capture_output=True)
        if subprocess.run([*git, "diff", "--cached", "--quiet"]).returncode == 0:
            return {"committed": False, "reason": "clean"}
        subprocess.run([*git, "commit", "--no-verify", "-q", "-m", message], check=True, capture_output=True)
        head = subprocess.run([*git, "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
        return {"committed": True, "head": head.stdout.strip()}
    except (subprocess.CalledProcessError, OSError) as exc:
        detail = getattr(exc, "stderr", b"") or b""
        return {"committed": False, "reason": detail.decode(errors="replace").strip() or repr(exc)}


def finalize(workspace: Path, episodes: list[dict] | None, stamp: str, *, wrap=None) -> dict:
    """Run every step; one step failing never stops the ones after it."""
    work = workspace / "work"
    session_dir = work / "logs" / f"session-{stamp}"
    report: dict = {"session_dir": session_dir.relative_to(workspace).as_posix(),
                    "episodes": None, "scratch_logs": [], "checks": [], "errors": []}

    def step(name, action):
        try:
            action()
        except Exception as exc:  # recorded, never raised: the session's work must still come out
            report["errors"].append(f"{name}: {exc!r}")

    def log_episodes():
        if episodes is not None:
            write_episode_log(episodes, session_dir / "episodes.tsv")
            report["episodes"] = len(episodes)
            report["folded"] = sum(1 for row in episodes if row.get("reason") == "success")

    def write_checks():
        report["checks"] = run_checks(workspace, wrap=wrap)
        session_dir.mkdir(parents=True, exist_ok=True)
        (session_dir / "checks.txt").write_text("".join(
            f"$ {c['cmd']}\nexit {c['returncode']}\n{c['tail']}\n\n" for c in report["checks"]))

    step("episode log", log_episodes)
    step("scratch logs", lambda: report.update(
        scratch_logs=copy_scratch_logs(workspace / "scratch", session_dir / "scratch")))
    step("checks", write_checks)
    step("commit", lambda: report.update(
        commit=commit_work(work, f"Harness: end-of-session snapshot ({stamp})")))
    return report


def recheck_after_guard(work: Path, result_file: Path, guard_file: Path) -> dict:
    """Bring the hand-over result in line with the library the work guard left.

    The checks ran on the actor's final tree. The guard runs afterwards and may
    put back an earlier, simulator-tested version of the control code, which is
    the one that gets scored. The scan is repeated on that code (it only reads
    files), and the checks that would have to execute the library again are
    marked as no longer describing it.
    """
    report = json.loads(result_file.read_text()) if result_file.is_file() else {"checks": []}
    reverted = bool(guard_file.is_file() and json.loads(guard_file.read_text()).get("reverted"))
    checks = [c for c in report.get("checks") or [] if c.get("cmd") != SCAN]
    if reverted:
        for check in checks:
            check["stale"] = True
    report["checks"] = checks + [scan_check(work)]
    report["guard_reverted"] = reverted
    result_file.write_text(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description="Re-check a fetched work/ after the work guard ran.")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--guard", type=Path, required=True)
    args = parser.parse_args()
    report = recheck_after_guard(args.work, args.result, args.guard)
    print("Re-check after guard:", [(c["cmd"], c["returncode"], c.get("stale", False)) for c in report["checks"]])


if __name__ == "__main__":
    main()
