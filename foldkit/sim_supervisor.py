"""Watchdog supervisor for the simulator process during practice sessions.

Runs the simulator in its own process group and polls the bridge's secret
/sim_health endpoint. If Isaac Sim deadlocks during a garment switch/reset
(no frame 0 within --reset-stall-s), exits unexpectedly, or the bridge flags
an invalid start or unstable physics, kills the process group, tells the bridge /sim_restarting, and
relaunches up to --max-restarts times between usable practice episodes.
A failure before the first frame replays the same start. A mid-episode crash
ends that attempt.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


def _post(url: str, path: str, body: dict | None = None, timeout: float = 5.0) -> dict:
    req = Request(
        url + path,
        json.dumps(body or {}).encode(),
        {"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def _kill_proc_group(proc: subprocess.Popen | None, grace: float = 5.0) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except OSError:
        proc.terminate()
    try:
        proc.wait(timeout=grace)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    except OSError:
        proc.kill()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        pass


def supervise(
    sim_url: str,
    sim_cmd: list[str],
    log_path: Path,
    *,
    reset_stall_s: float = 120.0,
    boot_stall_s: float = 300.0,
    max_restarts: int = 3,
    poll_interval: float = 2.0,
    env: dict[str, str] | None = None,
) -> int:
    stop_requested = False
    proc: subprocess.Popen | None = None

    def _on_signal(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    old_term = signal.getsignal(signal.SIGTERM)
    old_int = signal.getsignal(signal.SIGINT)
    try:
        signal.signal(signal.SIGTERM, _on_signal)
        signal.signal(signal.SIGINT, _on_signal)
    except ValueError:
        # Running inside a non-main thread (e.g., unit tests).
        old_term = old_int = None

    consecutive_restarts = 0
    last_usable_episode = -1
    try:
        with log_path.open("a", encoding="utf-8") as log_fh:
            while not stop_requested:
                launch_time = time.monotonic()
                proc = subprocess.Popen(
                    sim_cmd,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    env=env,
                    start_new_session=True,
                )
                failure_reason: str | None = None
                while not stop_requested:
                    # The last bridge update can mark the session complete just before
                    # the simulator exits. Read its state after checking the process.
                    rc = proc.poll()
                    try:
                        health = _post(sim_url, "/sim_health")
                    except (URLError, OSError, TimeoutError):
                        # Bridge went away (normal shutdown or fatal bridge error).
                        stop_requested = True
                        break
                    if health.get("ended"):
                        stop_requested = True
                        break
                    # /next_task can already have shut down the bad simulator
                    # by the time we poll. Preserve the cause even on exit 0.
                    if health.get("restart_requested"):
                        failure_reason = health["restart_requested"]
                        break
                    if rc is not None:
                        failure_reason = "simulator_exited" if rc == 0 else f"simulator_exited_{rc}"
                        break
                    awaiting = health.get("awaiting_first_frame_s")
                    if awaiting is not None and awaiting >= reset_stall_s:
                        failure_reason = f"simulator_reset_stall_{int(awaiting)}s"
                        break
                    if not health["connected"] and time.monotonic() - launch_time >= boot_stall_s:
                        failure_reason = f"simulator_boot_stall_{int(time.monotonic() - launch_time)}s"
                        break
                    time.sleep(poll_interval)

                if stop_requested:
                    break

                _kill_proc_group(proc)
                proc = None
                if health["last_usable_episode"] > last_usable_episode:
                    consecutive_restarts = 0
                    last_usable_episode = health["last_usable_episode"]
                if consecutive_restarts < max_restarts:
                    consecutive_restarts += 1
                    msg = (
                        f"\n[supervisor] {failure_reason}; restarting simulator "
                        f"({consecutive_restarts}/{max_restarts}) at episode {health['episode']}\n"
                    )
                    log_fh.write(msg)
                    log_fh.flush()
                    try:
                        reply = _post(sim_url, "/sim_restarting", {"reason": failure_reason})
                    except (URLError, OSError, TimeoutError):
                        break
                    if reply.get("ended"):
                        break
                    continue

                msg = (f"\n[supervisor] {failure_reason} after {max_restarts} restarts without "
                       f"a usable episode. Ending practice at episode {health['episode']}\n")
                log_fh.write(msg)
                log_fh.flush()
                try:
                    _post(sim_url, "/sim_exited", {"reason": failure_reason})
                except (URLError, OSError, TimeoutError):
                    pass
                return 1
        return 0
    finally:
        _kill_proc_group(proc)
        if old_term is not None:
            signal.signal(signal.SIGTERM, old_term)
        if old_int is not None:
            signal.signal(signal.SIGINT, old_int)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-url-file", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--reset-stall-s", type=float, default=120.0)
    parser.add_argument("--boot-stall-s", type=float, default=300.0)
    parser.add_argument("--max-restarts", type=int, default=3,
                        help="maximum simulator restarts without a usable practice episode in between")
    parser.add_argument("--poll-interval", type=float, default=2.0)
    parser.add_argument("cmd", nargs="*")
    args = parser.parse_args()
    sim_url = args.sim_url_file.read_text(encoding="utf-8").strip()
    sim_cmd = args.cmd or ["bash", "scripts/run-agent-sim.sh", str(args.sim_url_file)]
    raise SystemExit(
        supervise(
            sim_url,
            sim_cmd,
            args.log,
            reset_stall_s=args.reset_stall_s,
            boot_stall_s=args.boot_stall_s,
            max_restarts=args.max_restarts,
            poll_interval=args.poll_interval,
        )
    )


if __name__ == "__main__":
    main()
