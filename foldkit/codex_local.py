"""Run the subscription-authenticated researcher locally. No SkyPilot imports or credentials."""
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from .harnesses import parse_codex_output
from .local_tools import call, ssh

ROOT = Path(__file__).resolve().parents[1]
WALL_SECONDS = 142 * 60
PROMPT = """You are running a bounded folding research experiment. Use the fold MCP tools.
The authoritative workspace, work/ Git repository, fixtures and simulator are on the Train VM.
Start with practice(command="cat TASK.md; ls -a; ls work"). Read inherited notes and Dev feedback
if present. Use practice for shell commands including Python, git, writing files and running trials.
Use image(path=...) for remote camera PNGs. The robot is only reachable inside practice.
Your local directory is disposable offline scratch. download(path=...) makes a local read-only
snapshot. You may develop files locally and upload(path="work/...") or upload(path="scratch/...")
to the matching remote path. Only the remote work/ is retained and scored.
Build and improve a reusable autonomous python -m work.fold from the available observations and
Train evidence across all four categories. The goal is first-try success on unseen garments and
starts within 600 steps. The verifier supplies no practice labels or scorer feedback. Own your
diagnosis, experiments and retry decisions. Run the actual policy on Train before handover.
Keep work/STATE.md and work/README.md current and commit verified milestones on the VM.
Check r.budget() and avoid simulator stalls. The time and episode limits apply, no API dollar cap.
Never request credentials or access the evaluator, prior experiments, or unrelated files.
"""


def clean_env():
    keys = ("HOME", "USER", "LOGNAME", "PATH", "LANG", "LC_ALL", "TMPDIR", "CODEX_HOME",
            "SSH_AUTH_SOCK", "SYSTEMROOT")
    return {k: os.environ[k] for k in keys if k in os.environ}


def preflight():
    if not (ROOT / ".venv/bin/python").is_file():
        raise RuntimeError("run uv sync --locked before starting local research")
    env = clean_env()
    for program in ("codex", "ssh", "rsync"):
        if not shutil.which(program):
            raise RuntimeError(f"{program} missing on the local machine")
    result = subprocess.run(["codex", "login", "status"], capture_output=True, text=True,
                            timeout=20, env=env)
    if result.returncode or "logged in using chatgpt" not in (result.stdout+result.stderr).lower():
        raise RuntimeError("codex-local requires codex login with ChatGPT on this machine")
    help_text = subprocess.check_output(["codex", "exec", "--help"], env=env, text=True, timeout=20)
    if not all(flag in help_text for flag in ("--ignore-user-config", "--ignore-rules", "--ephemeral")):
        raise RuntimeError("local Codex CLI needs an update")


def command(cluster, tag, workspace, model, effort):
    # The MCP process is trusted. Model-generated local shells have neither SSH nor network access.
    args = ["-I", str(ROOT / "foldkit/local_tools.py"), cluster, tag, str(workspace)]
    python = ROOT / ".venv/bin/python"
    reads = [workspace.parent / "snapshots", python.parent.parent, python.resolve().parent.parent]
    rules = ', '.join(json.dumps(str(p))+'="read"' for p in reads)
    # Only the fixed Train adapter can use these four tools without an interactive prompt.
    allowed = ["practice", "image", "download", "upload"]
    approvals = ", ".join(name+'={approval_mode="approve"}' for name in allowed)
    settings = [
        'forced_login_method="chatgpt"', 'approval_policy="never"', 'web_search="disabled"',
        'default_permissions="research"',
        'permissions.research.filesystem={":minimal"="read",":workspace_roots"={ "."="write" },'+rules+'}',
        'permissions.research.network.enabled=false',
        'shell_environment_policy.inherit="none"',
        'shell_environment_policy.set={PATH='+json.dumps(f"{python.parent}:/usr/bin:/bin")+
        ',HOME='+json.dumps(str(workspace))+',TMPDIR='+json.dumps(str(workspace / "scratch"))+'}',
        'mcp_servers.fold={command='+json.dumps(sys.executable)+',args='+json.dumps(args)+
        ',enabled_tools='+json.dumps(allowed)+',tools={'+approvals+'}'+
        ',env_vars=["SSH_AUTH_SOCK"],required=true,tool_timeout_sec=660}',
        'model_reasoning_effort='+json.dumps(effort),
    ]
    return ["codex", "exec", "--json", "--ephemeral", "--ignore-user-config", "--ignore-rules",
            "--skip-git-repo-check", "-C", str(workspace),
            *(["--model", model] if model != "default" else []),
            *(part for setting in settings for part in ("-c", setting)), "-"]


def smoke_failure(log, episodes):
    """A completed CLI turn can still mean every tool was denied."""
    succeeded = set()
    for line in log.read_text().splitlines():
        event = json.loads(line)
        item = event.get("item") or {}
        if (event.get("type") == "item.completed" and item.get("server") == "fold"
                and item.get("status") == "completed" and not item.get("error")
                and item.get("result") and not item["result"].get("isError")):
            succeeded.add(item.get("tool"))
    missing = {"practice", "image"} - succeeded
    if missing:
        return "Smoke test missing successful calls to " + ", ".join(sorted(missing))
    if not any(json.loads(line).get("targets_issued", 0) > 0 for line in episodes.read_text().splitlines()):
        return "Smoke test issued no robot actions"
    return None


def signal_job(cluster, tag, action, timeout=15):
    try:
        return subprocess.run(ssh(cluster, tag, action), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, timeout=timeout).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _save_timing(receipt, logs, seconds):
    """Record active time on the Mac even if the VM or result transfer fails."""
    if receipt is not None:
        if seconds is None:
            # Reserve once. Concurrent launches must not replace the first attempt.
            receipt.touch(exist_ok=False)
        tmp = receipt.with_suffix(".tmp")
        tmp.write_text(json.dumps({"results": str(logs.parent.resolve()), "research_seconds": seconds}))
        tmp.replace(receipt)


def drive(cluster, tag, model, effort, stopped, logs, *, seconds=WALL_SECONDS, smoke=False, receipt=None):
    """Wait for the job-specific preflight, then maintain the remote lease while Codex runs."""
    logs.mkdir(parents=True, exist_ok=True)
    try:
        print("Waiting for Train actor preflight over SSH...", flush=True)
        while not stopped.is_set():
            if signal_job(cluster, tag, "pulse"):
                break
            stopped.wait(5)
        if stopped.is_set():
            raise RuntimeError("practice job exited before the local researcher connected")
        with tempfile.TemporaryDirectory(prefix="fold-offline-") as tmp:
            root = Path(tmp).resolve()
            workspace = root / "workspace"
            (root / "snapshots").mkdir()
            (workspace / "scratch").mkdir(parents=True)
            (workspace / "work").mkdir()
            shutil.copy(ROOT / "TASK.md", workspace)
            probe = call({"name": "practice", "arguments": {"command":
                          "test -f TASK.md && test -d work/.git && python -c 'from foldkit import Robot; print(Robot().budget())'"}},
                         ssh(cluster, tag, "run"), workspace)
            if probe["isError"]:
                raise RuntimeError("Practice tools unavailable: " + probe["content"][0]["text"])
            print("Connected to Train. Starting local Codex. Events:", logs / "codex.jsonl", flush=True)
            shutil.copytree(ROOT / "foldkit", workspace / "foldkit",
                            ignore=shutil.ignore_patterns("__pycache__", "bridge.py", "eval_suite.py", "train_accounting.py",
                                                         "train_variation.py", "train_garment.py", "garment_geometry.py", "placement.py",
                                                         "work_guard.py", "codex_local.py", "local_tools.py"))
            cmd = command(cluster, tag, workspace, model, effort)
            prompt = PROMPT
            if smoke:
                prompt += ("\nThis is a four-episode connectivity smoke test only. Use a camera image, "
                           "exercise a short Train trial, inspect a recording, and finish within 15 minutes. "
                           "There is no Dev evaluation.")
            else:
                prompt += ("\nCheck r.spec().get('train_variation', 'off') for physical Train settings. "
                           "foldkit.variants can stress-test recognition offline on recorded Train clouds. "
                           "Keep synthetic checks separate from physical fold results. "
                           f"\nAt most {seconds} seconds of researcher time remain in this round. "
                           "Check r.budget()['session_seconds_left'] before long trials. "
                           "Leave time to finish your notes, commit tested work and end your turn "
                           "before the deadline, even if episodes remain. A forced timeout pauses Dev.")
            log = logs / "codex.jsonl"
            err = logs / "codex.stderr"
            failure = None
            with log.open("w") as out, err.open("w") as errors:
                # Reserve this attempt before starting the clock. A hard kill must
                # leave a visible unresolved attempt, never a fresh allowance.
                _save_timing(receipt, logs, None)
                proc = None
                started = time.monotonic()
                deadline = started + seconds
                try:
                    proc = subprocess.Popen(cmd, cwd=workspace, env=clean_env(), stdin=subprocess.PIPE,
                                            stdout=out, stderr=errors, text=True, start_new_session=True)
                    proc.stdin.write(prompt)
                    proc.stdin.close()
                    last_seen = time.monotonic()
                    while proc.poll() is None:
                        if stopped.is_set() or time.monotonic() >= deadline:
                            failure = "practice job ended" if stopped.is_set() else "wall time exhausted"
                            break
                        try:
                            proc.wait(timeout=min(15, max(.01, deadline-time.monotonic())))
                        except subprocess.TimeoutExpired:
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                continue
                            if signal_job(cluster, tag, "pulse", timeout=min(15, remaining)):
                                last_seen = time.monotonic()
                            if time.monotonic()-last_seen > 75:
                                failure = "lost SSH heartbeat"
                                break
                finally:
                    elapsed = min(seconds, math.ceil(time.monotonic() - started)) if proc else 0
                    if proc is not None and proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGTERM)
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            os.killpg(proc.pid, signal.SIGKILL)
                            proc.wait()
                    _save_timing(receipt, logs, elapsed)
            output = log.read_text(errors="replace")
            parsed = parse_codex_output(output, err.read_text(errors="replace"), proc.returncode, model)
            parsed.usage.pop("total_cost_usd", None)
            if parsed.status != "completed":
                failure = failure or parsed.status
            if not any('"turn.completed"' in line for line in output.splitlines()):
                failure = failure or "missing completed Codex turn"
            print("Codex session:", failure or "completed", parsed.usage, flush=True)
            result = dict(harness="codex-local", status="error" if failure else "completed",
                          usage=parsed.usage, text=parsed.text, billing="chatgpt", research_seconds=elapsed)
            if failure:
                result["fatal_error"] = failure
            return result
    finally:
        signal_job(cluster, tag, "finish")


def checkpoint(practice_dir):
    """Accept only complete, guard-certified policies as a resumption or scoring baseline."""
    from .work_guard import control_files, control_digest
    work = practice_dir / "work"
    guard = practice_dir / "work-guard.json"
    if not guard.is_file() or not (work / "fold.py").is_file():
        return False
    if any(p.is_symlink() for p in work.rglob("*")):
        return False
    report = json.loads(guard.read_text())
    field = {"verified": "digest", "reverted_untested": "restored_digest"}.get(report.get("status"))
    return bool(field and report.get(field) == control_digest(control_files(work)))


def used_episodes(practice_dir):
    """Count allocated Train slots, including a live episode cut short during a disconnect."""
    events = practice_dir / "episode.jsonl"
    count = 0
    if events.is_file():
        with events.open() as stream:
            for line in stream:
                if '"start"' not in line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("event") == "start":
                    count = max(count, event["episode"] + 1)
    return count
