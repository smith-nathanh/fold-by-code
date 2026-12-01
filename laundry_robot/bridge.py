"""One LeHome remote-policy session, shared by sequential terminal clients."""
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

from .png import write_png

# Longest run of targets one submission may carry. At about 0.35 s of wall time
# per simulated step this stays well inside the actor's shell and HTTP timeouts.
MAX_CHUNK = 300


# No arm joint can pass 2.8 rad. A reading beyond this means the physics diverged.
MAX_JOINT_READING = 4.0


class Session:
    """One garment and seed, attempted over one or more episodes from the same start."""

    def __init__(self, garment, kind, seed, budget, log, timeout=500, episodes=1,
                 frames=None, frame_every=5, poses=None,
                 choose_pose=False):
        self.task = dict(garment_name=garment, garment_type=kind, seed=seed,
                         ep_idx=0, stop_on_success=True)
        # One garment start pose per episode, [x, y, z, roll, pitch, yaw], or None to
        # let the simulator draw the start from the seed.
        if poses is not None and len(poses) != episodes:
            raise ValueError("give one start pose for each episode")
        self.poses = poses
        if poses is not None:
            self.task["initial_pose"] = poses[0]
        # For diagnosis only: let the actor name the next episode's garment pose.
        self.choose_pose = choose_pose
        self.next_pose = None
        self.budget = budget
        self.episodes = episodes
        self.frames = frames  # folder for the overhead view of every few steps, or None
        self.frame_every = frame_every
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
        self.episode = 0
        self.steps = 0
        self.episode_ended = None  # why this episode stopped; None while it runs
        self.next_wanted = False
        self.ended = None  # why the whole session stopped
        self.start = monotonic()

    def record(self, **event):
        self.log.write(json.dumps(dict(elapsed_s=monotonic()-self.start, **event)) + "\n")
        self.log.flush()

    def finish_episode(self, reason, session_over=False):
        if self.episode_ended is None:
            self.episode_ended = reason
            self.pending.clear()
            self.frame = None
            self.record(event="episode_end", episode=self.episode, reason=reason,
                        targets_issued=self.steps)
        if self.ended is None and (session_over or self.episode + 1 >= self.episodes):
            self.ended = reason
            self.record(event="end", reason=reason, targets_issued=self.steps)
        self.changed.notify_all()

    def finish(self, reason):
        self.finish_episode(reason, session_over=True)

    def status(self):
        return {"done": True, "reason": self.episode_ended, "targets_issued": self.steps,
                "episode": self.episode,
                "episodes_left": 0 if self.ended else self.episodes - self.episode - 1}

    def handle(self, path, data):
        with self.changed:
            if path == "/actor/observe":
                if not self.changed.wait_for(lambda: self.frame or self.episode_ended, self.timeout):
                    raise TimeoutError("no simulator observation arrived")
                if self.frame is None:
                    return self.status()
                waited = monotonic() - self.frame_at
                return {**self.frame, "stall_seconds_left": round(self.timeout - waited, 1)}
            if path == "/actor/spec":
                return {"action_budget": self.budget, "episodes": self.episodes,
                        "max_chunk": MAX_CHUNK,
                        "stall_timeout_s": self.timeout, "cameras": ["top", "left", "right"],
                        "scene": self.scene}
            if path == "/actor/reset":
                if self.ended or self.episode + 1 >= self.episodes:
                    raise ValueError("no episodes left in this session")
                pose = data.get("pose")
                if pose is not None:
                    if not self.choose_pose:
                        raise ValueError("this session does not let the actor place the garment")
                    if not isinstance(pose, list) or len(pose) != 6 or not all(
                            type(x) in (int, float) and math.isfinite(x) for x in pose):
                        raise ValueError("a pose is six finite numbers: x, y, z, roll, pitch, yaw")
                self.next_pose = pose
                wanted = self.episode + 1
                self.finish_episode("reset")
                self.next_wanted = True
                self.changed.notify_all()
                if not self.changed.wait_for(
                        lambda: self.ended or (self.episode == wanted and self.frame), self.timeout):
                    raise TimeoutError("the simulator did not start the next episode")
                if self.frame is None:
                    return self.status()
                return {**self.frame, "stall_seconds_left": self.timeout}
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
                    self.finish_episode("budget" if self.steps == self.budget else "simulator_ended")
                    # The simulator waits here, between episodes, until the actor
                    # asks for the next one.
                    if not self.changed.wait_for(lambda: self.ended or self.next_wanted, self.timeout):
                        self.finish("actor_timeout")
                    if self.ended:
                        return {"shutdown": True}
                    self.episode += 1
                    self.steps = 0
                    self.episode_ended = None
                    self.next_wanted = False
                    self.task["ep_idx"] = self.episode
                    if self.poses is not None:
                        self.task["initial_pose"] = self.poses[self.episode]
                    elif self.choose_pose:
                        self.task["initial_pose"] = self.next_pose
                self.session = session
                self.started = True
                self.record(event="start", episode=self.episode, task=self.task, budget=self.budget)
                return self.task
            if not self.started:
                raise ValueError("simulator must request a task first")
            if path == "/reset":
                self.record(event="reset", episode=self.episode,
                            garment_info=data.get("garment_info"),
                            augmentation_info=data.get("augmentation_info"))
                return {}
            if path in ("/infer", "/update_check_status"):
                names = dict(check_status="check_status", check_distances="check_distances",
                             joints="observation.state", effort="joint_effort")
                seen = {name: data[key] for name, key in names.items() if key in data}
                if seen:
                    self.record(event="progress", step=self.steps, **seen)
            if path == "/update_check_status":
                self.finish_episode("success")
                return {}
            if path != "/infer":
                raise ValueError("unknown endpoint")
            if data.get("scene"):
                self.scene = data["scene"]
            if data.get("observer_error") and not self.observer_error:
                self.observer_error = data["observer_error"]
                self.record(event="observer_error", error=self.observer_error)
            if self.episode_ended:
                return {"stop": True}
            if self.frames and self.steps % self.frame_every == 0:
                # For watching the run afterwards. The actor never sees these.
                folder = self.frames / f"episode-{self.episode}"
                folder.mkdir(parents=True, exist_ok=True)
                try:
                    write_png(data["observation.images.top_rgb"], folder / f"{self.steps:05d}.png", 1)
                except (KeyError, ValueError, TypeError, OSError) as error:
                    self.record(event="frame_error", error=repr(error))
                    self.frames = None
            joints = data["observation.state"]
            if not all(math.isfinite(x) and abs(x) <= MAX_JOINT_READING for x in joints):
                # The physics diverged. Stop now; the rest of the chunk would be
                # played into a broken simulation and the readings mean nothing.
                self.finish_episode("simulator_unstable")
                return {"stop": True}
            if self.steps >= self.budget:
                self.finish_episode("budget")
                return {"stop": True}
            if not self.pending:
                if self.frame is not None:
                    raise ValueError("another inference request is pending")
                self.frame = {
                    "frame": uuid4().hex, "episode": self.episode,
                    "episodes_left": self.episodes - self.episode - 1,
                    "step": self.steps, "remaining": self.budget-self.steps,
                    "joints": joints,
                    "effort": data.get("joint_effort"),
                    "images": {name: data[f"observation.images.{name}_rgb"]
                               for name in ("top", "left", "right")},
                    "depth": data.get("top_depth"),
                    "wrist_cameras": data.get("wrist_cameras"),
                }
                self.frame_at = monotonic()
                self.changed.notify_all()
                if not self.changed.wait_for(lambda: self.pending or self.episode_ended, self.timeout):
                    self.finish("actor_timeout")
                if self.episode_ended:
                    return {"stop": True}
            self.steps += 1
            return {"actions": self.pending.popleft()}


def server_for(session, port):
    simulator_prefix = "/sim/" + secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path in ("/actor/observe", "/actor/submit", "/actor/spec", "/actor/reset"):
                route = self.path
            elif self.path.startswith(simulator_prefix + "/"):
                route = self.path[len(simulator_prefix):]
            else:
                self.send_error(403)
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                result = session.handle(route, body)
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
    parser.add_argument("--budget", type=int, default=600, help="actions per episode")
    parser.add_argument("--episodes", type=int, default=1,
                        help="episodes the actor may run from the same start")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--frames", type=Path, help="save the overhead view here every few steps")
    parser.add_argument("--frame-every", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=500,
                        help="seconds the simulator waits for the actor before the session ends")
    parser.add_argument("--pose", type=float, nargs="+", metavar="N",
                        help="garment start as x y z roll pitch yaw, instead of the start the "
                             "seed draws: six numbers for every episode, or six per episode")
    parser.add_argument("--choose-pose", action="store_true",
                        help="diagnosis only: let the actor place the garment at each reset")
    args = parser.parse_args()
    if args.budget <= 0 or args.episodes <= 0:
        parser.error("--budget and --episodes must be positive")
    poses = None
    if args.pose:
        if len(args.pose) not in (6, 6 * args.episodes):
            parser.error("--pose takes six numbers, or six for each episode")
        poses = [args.pose[i:i + 6] for i in range(0, len(args.pose), 6)]
        poses = poses * args.episodes if len(poses) == 1 else poses
    args.log.parent.mkdir(parents=True, exist_ok=True)
    os.umask(0o077)
    with args.log.open("x") as log:
        session = Session(args.garment, args.kind, args.seed, args.budget, log,
                          episodes=args.episodes, frames=args.frames,
                          frame_every=args.frame_every, timeout=args.timeout,
                          choose_pose=args.choose_pose,
                          poses=poses)
        with server_for(session, args.port) as server:
            url_file = args.log.with_suffix(args.log.suffix + ".sim-url")
            with url_file.open("x") as output:
                output.write(server.simulator_url + "\n")
            print(f"Listening on http://127.0.0.1:{server.server_port}", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                with session.changed:
                    session.finish("operator_interrupted")
            finally:
                url_file.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
