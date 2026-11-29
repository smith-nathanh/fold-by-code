"""One LeHome remote-policy episode, shared by sequential terminal clients."""
import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
import secrets
from pathlib import Path
from threading import Condition
from time import monotonic
from uuid import uuid4

# Longest run of targets one submission may carry. At about 0.35 s of wall time
# per simulated step this stays well inside the actor's shell and HTTP timeouts.
MAX_CHUNK = 300


class Episode:
    def __init__(self, garment, kind, seed, budget, log, timeout=500):
        self.task = dict(garment_name=garment, garment_type=kind, seed=seed,
                         ep_idx=0, stop_on_success=True)
        self.budget = budget
        self.log = log
        self.timeout = timeout
        self.changed = Condition()
        self.started = False
        self.session = None
        self.frame = None
        self.frame_at = None
        self.scene = None
        self.observer_error = None
        self.pending = deque()
        self.steps = 0
        self.ended = None
        self.start = monotonic()

    def record(self, **event):
        self.log.write(json.dumps(dict(elapsed_s=monotonic()-self.start, **event)) + "\n")
        self.log.flush()

    def finish(self, reason):
        if self.ended is None:
            self.ended = reason
            self.pending.clear()
            self.frame = None
            self.record(event="end", reason=reason, targets_issued=self.steps)
            self.changed.notify_all()

    def handle(self, path, data):
        with self.changed:
            if path == "/actor/observe":
                if not self.changed.wait_for(lambda: self.frame or self.ended, self.timeout):
                    raise TimeoutError("no simulator observation arrived")
                if self.frame is None:
                    return {"done": True, "reason": self.ended, "targets_issued": self.steps}
                waited = monotonic() - self.frame_at
                return {**self.frame, "stall_seconds_left": round(self.timeout - waited, 1)}
            if path == "/actor/spec":
                return {"action_budget": self.budget, "max_chunk": MAX_CHUNK,
                        "stall_timeout_s": self.timeout, "cameras": ["top", "left", "right"],
                        "scene": self.scene}
            if path == "/actor/submit":
                if self.frame is None or data.get("frame") != self.frame["frame"]:
                    raise ValueError("frame expired or already consumed")
                rows = data.get("targets")
                if not isinstance(rows, list) or not 1 <= len(rows) <= min(MAX_CHUNK, self.budget-self.steps):
                    raise ValueError(f"chunk exceeds 1–{MAX_CHUNK} targets or remaining budget")
                for row in rows:
                    if not isinstance(row, list) or len(row) != 12 or not all(
                        type(x) in (int, float) and math.isfinite(x) for x in row
                    ):
                        raise ValueError("each target must contain 12 finite joint angles")
                self.record(event="submit", frame=self.frame["frame"], targets=rows)
                self.pending.extend(rows)
                self.frame = None
                self.changed.notify_all()
                return {"accepted": len(rows)}

            if path == "/launch_config":
                return {**self.task, "budget": self.budget}

            session = data.get("session_id", "default")
            if self.session is not None and session != self.session:
                raise ValueError("bridge already assigned to another simulator")
            if path == "/ping":
                return {}
            if path == "/next_task":
                if self.started:
                    self.finish("budget" if self.steps == self.budget else "simulator_ended")
                    return {"shutdown": True}
                self.session = session
                self.started = True
                self.record(event="start", task=self.task, budget=self.budget)
                return self.task
            if not self.started:
                raise ValueError("simulator must request a task first")
            if path == "/reset":
                self.record(event="reset", garment_info=data.get("garment_info"),
                            augmentation_info=data.get("augmentation_info"))
                return {}
            if path in ("/infer", "/update_check_status"):
                checks = {key: data[key] for key in ("check_status", "check_distances") if key in data}
                if checks:
                    self.record(event="progress", step=self.steps, **checks)
            if path == "/update_check_status":
                self.finish("success")
                return {}
            if path != "/infer":
                raise ValueError("unknown endpoint")
            if data.get("scene"):
                self.scene = data["scene"]
            if data.get("observer_error") and not self.observer_error:
                self.observer_error = data["observer_error"]
                self.record(event="observer_error", error=self.observer_error)
            if self.ended or self.steps >= self.budget:
                self.finish("budget")
                return {"stop": True}
            if not self.pending:
                if self.frame is not None:
                    raise ValueError("another inference request is pending")
                self.frame = {
                    "frame": uuid4().hex, "step": self.steps, "remaining": self.budget-self.steps,
                    "joints": data["observation.state"],
                    "images": {name: data[f"observation.images.{name}_rgb"]
                               for name in ("top", "left", "right")},
                    "depth": data.get("top_depth"),
                }
                self.frame_at = monotonic()
                self.changed.notify_all()
                if not self.changed.wait_for(lambda: self.pending or self.ended, self.timeout):
                    self.finish("actor_timeout")
                if self.ended:
                    return {"stop": True}
            self.steps += 1
            return {"actions": self.pending.popleft()}


def server_for(episode, port):
    simulator_prefix = "/sim/" + secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path in ("/actor/observe", "/actor/submit", "/actor/spec"):
                route = self.path
            elif self.path.startswith(simulator_prefix + "/"):
                route = self.path[len(simulator_prefix):]
            else:
                self.send_error(403)
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                result = episode.handle(route, body)
                status = 200
            except (KeyError, ValueError, TypeError, TimeoutError) as exc:
                status, result = 400, {"error": str(exc)}
            payload = json.dumps(result).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.simulator_url = f"http://127.0.0.1:{server.server_port}{simulator_prefix}"
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--garment", required=True)
    parser.add_argument("--kind", default="top_long")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budget", type=int, default=600)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()
    if args.budget <= 0:
        parser.error("--budget must be positive")
    args.log.parent.mkdir(parents=True, exist_ok=True)
    os.umask(0o077)
    with args.log.open("x") as log:
        episode = Episode(args.garment, args.kind, args.seed, args.budget, log)
        with server_for(episode, args.port) as server:
            url_file = args.log.with_suffix(args.log.suffix + ".sim-url")
            with url_file.open("x") as output:
                output.write(server.simulator_url + "\n")
            print(f"Listening on http://127.0.0.1:{server.server_port}", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                with episode.changed:
                    episode.finish("operator_interrupted")
            finally:
                url_file.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
