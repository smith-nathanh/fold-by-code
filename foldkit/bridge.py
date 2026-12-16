"""One LeHome remote-policy session, shared by sequential terminal clients."""
import argparse
from collections import deque
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
import re
import secrets
import signal
import subprocess
import tempfile
import zlib
from pathlib import Path
from threading import Condition, Thread
from time import monotonic
from uuid import uuid4

from .diagnostics import Archive, Trace
from .png import write_png
from .train_variation import MODES, draw, placement_digest, validate_pool
from .video import encode_episode_frames
from .work_guard import ChangedControlFiles, SnapshotStore, control_digest, control_files

# Longest run of targets one submission may carry. At about 0.35 s of wall time
# per simulated step this stays well inside the actor's shell and HTTP timeouts.
MAX_CHUNK = 300


# No arm joint can pass 2.8 rad. A reading beyond this means the physics diverged.
MAX_JOINT_READING = 4.0

# The upstream scorer recomputes its conditions at reset and then on every 30th
# step (29, 59, 89, ...); between those it repeats its last values. Measured on
# every practice log up to 2026-12-04.
SCORE_EVERY = 30

# Keep one overhead frame per this many steps of the running episode, for the
# actor's trial montage. They are frames the actor could have observed itself.
TRAIL_EVERY = 60

# Public calibration fields from scripts/sim-observer.py. Do not pass unrelated
# simulator metadata or diagnostic messages on to a frozen policy.
EVAL_SCENE_FIELDS = {"top_camera_position", "top_camera_quat_ros_wxyz", "top_camera_intrinsics"} | {
    f"{arm}_{field}" for arm in ("left", "right")
    for field in ("base_position", "root_position", "base_quat_wxyz", "root_quat_wxyz",
                  "joint_names", "joint_limits", "wrist_camera_intrinsics")
}


def official_conditions(count):
    """How many of the simulator's conditions the competition's own checker tests.

    The simulator we run appends three left-on-right proximity conditions for long
    trousers (seven in all) and waits for them too. The competition's check_pant_long
    has only the first four, so those four decide a trouser fold here.
    """
    return 4 if count == 7 else count


def scored_step(step):
    """The step on which the scorer last computed the values seen at ``step``."""
    return 0 if step < SCORE_EVERY - 1 else step - (step + 1) % SCORE_EVERY


def _evaluation_observation(obs):
    """Give the policy a single trial's view without changing the verifier's ledger."""
    fields = ("frame", "step", "remaining", "stall_seconds_left", "joints", "images",
              "depth", "wrist_cameras", "done", "reason", "targets_issued")
    return {**{key: obs[key] for key in fields if key in obs},
            "episode": 0, "episodes_left": 0, "start_index": 0, "start_attempt": 0,
            "starts_total": 1, "starts_folded": int(obs.get("reason") == "success"),
            "can_retry_same_start": False}


class Session:
    """One or more garment tasks/starts attempted over one or more episodes."""

    def __init__(self, garment, kind, seed, budget, log, timeout=500, episodes=1,
                 frames=None, frame_every=5, encode_video=False, poses=None,
                 choose_pose=False, max_attempts_per_start=3, tasks=None,
                 practice_pool=None, seed_base=100, reset_timeout=None,
                 work_dir=None, work_user=None, verified_snapshots=None,
                 expose_checks=False, expose_effort=False, demos=None,
                 experience=None, prior_experience=None, pictures=False, train_variation="off"):
        if max_attempts_per_start <= 0:
            raise ValueError("max_attempts_per_start must be positive")
        self.practice_pool = None
        if train_variation not in MODES:
            raise ValueError("unknown Train variation mode")
        if train_variation != "off":
            if not expose_checks or tasks is not None or poses is not None or choose_pose:
                raise ValueError("variation requires Train practice with scorer feedback")
            validate_pool(practice_pool)
            if not 100 <= seed_base < 900:
                raise ValueError("variation requires standard Train seeds (100..899)")
        self.train_variation = train_variation
        # Public ledger identity, unrelated to simulator URLs and trial leases.
        self.practice_session_id = uuid4().hex if practice_pool is not None else None
        self.demos = {}
        self.practice_cursors = {}
        self.practice_seed_base = int(seed_base)
        self.practice_seed_step = 0
        self.next_practice_request = None
        self.next_practice_start = None
        if practice_pool is not None:
            pool = {str(k): [str(g) for g in v] for k, v in practice_pool.items() if v}
            if not pool:
                raise ValueError("practice_pool must have at least one non-empty category")
            self.practice_pool = pool
            self.practice_cursors = {k: 0 for k in pool}
            start_kind = kind if kind in pool else next(iter(pool))
            if garment in pool[start_kind]:
                start_idx = pool[start_kind].index(garment)
            else:
                start_idx = 0
            self.practice_cursors[start_kind] = (start_idx + 1) % len(pool[start_kind])
            self.tasks = [self._make_practice_task(start_kind, start_idx)]
            # Organizers' demonstrations for the practice garments, by category
            # then pool position: [{"pose": [...], "actions": [[12], ...]}, ...].
            for cat, by_garment in (demos or {}).items():
                if cat in pool:
                    self.demos[cat] = [list(by_garment.get(name) or []) for name in pool[cat]]
            self.poses = None
            self.varied_starts = True
        elif tasks is not None:
            tasks = [dict(t) for t in tasks]
            if not tasks:
                raise ValueError("tasks must not be empty")
            self.tasks = tasks
            self.poses = None
            self.varied_starts = len(self.tasks) > 1
        else:
            if poses is not None:
                poses = list(poses)
                if not poses:
                    raise ValueError("poses must not be empty")
                self.tasks = [
                    {"garment": garment, "kind": kind, "seed": seed, "pose": pose}
                    for pose in poses
                ]
            else:
                self.tasks = [{"garment": garment, "kind": kind, "seed": seed}]
            self.poses = poses
            self.varied_starts = len(self.tasks) > 1
        self.max_attempts_per_start = max_attempts_per_start
        self.task = dict(ep_idx=0, stop_on_success=True)
        # Pooled Train runs use the practice supervisor, including clean
        # controls and demos. Held-out evaluation has its own recovery loop.
        self.guard_train = self.practice_pool is not None and expose_checks
        if self.guard_train:
            self.task["check_placement"] = True
        self.restart_requested = None
        self._apply_task(0)
        # For diagnosis only: let the actor name the next episode's garment pose.
        self.choose_pose = choose_pose
        self.next_pose = None
        self.budget = budget
        self.episodes = episodes
        self.frames = frames  # folder for the overhead view of every few steps, or None
        self.frame_every = frame_every
        self.encode_video = bool(encode_video)
        self._encoders: list[Thread] = []
        self.work_dir = Path(work_dir) if work_dir else None
        self.work_user = work_user
        self.snapshot_store = SnapshotStore(verified_snapshots) if (work_dir and verified_snapshots) else None
        self.log = log
        self.timeout = timeout
        self.reset_timeout = timeout if reset_timeout is None else reset_timeout
        self.changed = Condition()
        self.started = False
        self.restarting_sim = False
        self.sim_restarts = 0
        self.last_usable_episode = -1
        self.reset_started_at = None
        self.actor_reset_allowed = True
        self.session = None
        self.frame = None
        self.frame_at = None
        self.last_observation = None
        self.scene = None
        self.observer_error = None
        self.pending = deque()
        self.episode = 0
        self.start_index = 0
        self.start_attempt = 0
        self.starts_folded = set()
        # Practice-only: show the actor the scorer's per-condition flags and
        # distances. Off for every evaluation, where work.fold must fold blind.
        self.expose_checks = bool(expose_checks)
        self.checks = None  # latest {"passed", "distances", "scored_step"} from the simulator
        self.final_checks = None  # the last reading of the episode that most recently ended
        # Diagnosis only: joint torque is not in the official observation, so a
        # library built on it could not run under the competition's evaluator.
        self.expose_effort = bool(expose_effort)
        self.review_dir = None
        self.review_scores = {}
        self.last_review_step = -1
        self.review_error = None
        self.trail = []  # sparse overhead frames of the current or last episode
        self.history = []  # one public row per finished episode, for /actor/history
        self.episode_digest = None  # work/ control-code digest last submitted this episode
        self.submitted_sources = set()
        self.submitted_digests = set()
        self.trial_started_this_episode = False
        self.trial_id = None
        self.trial_checkout = None
        self.trial_module = None
        self.trial_revision = None
        self.trial_expected_digest = None
        self.trial_deadline = 0.0
        self.next_same_start = False
        self.steps = 0
        self.episode_ended = None  # why this episode stopped; None while it runs
        self.next_wanted = False
        self.ended = None  # why the whole session stopped
        self.archive = (Archive(experience, prior_experience, self.practice_pool, self.train_variation)
                        if experience and self.practice_pool and self.expose_checks else None)
        self.pictures = pictures
        self.trace = self._new_trace()
        self.start = monotonic()

    def _new_trace(self):
        folder = self.archive.root / f"{self.practice_session_id}-{self.episode}" if self.archive else None
        sim_log = Path(self.log.name).with_name("sim.log") if isinstance(getattr(self.log, "name", None), str) else None
        return Trace(folder, self.pictures, sim_log)

    def _record_trace(self, operation, *args):
        try:
            return operation(*args)
        except (ValueError, KeyError, OSError, TypeError, RuntimeError, IndexError) as exc:
            if not self.trace.errors:
                self.trace.errors.append(str(exc))
                self.record(event="recording_error", episode=self.episode, error=str(exc))

    def _make_practice_task(self, category, garment_index, demo=None, variation=None):
        pool = self.practice_pool[category]
        idx = int(garment_index) % len(pool)
        if demo is not None:
            # Lay the garment where the demonstration was recorded.
            return {"garment": pool[idx], "kind": category, "seed": 0,
                    "pose": list(self.demos[category][idx][demo]["pose"]),
                    "garment_index": idx, "demo": demo}
        # Standard practice starts cycle within 100..899, including later rounds.
        seed = self.practice_seed_base + (self.practice_seed_step % 800)
        if 100 <= self.practice_seed_base < 900:
            seed = 100 + (seed - 100) % 800
        self.practice_seed_step += 1
        task = {
            "garment": pool[idx],
            "kind": category,
            "seed": seed,
            "reseed_garment_rng": True,
            "garment_index": idx,
        }
        mode = variation if variation is not None else self.train_variation
        if mode != "off":
            task["train_variant"] = draw(mode, category, pool[idx], seed, self.practice_pool)
        return task

    def _apply_task(self, index):
        spec = self.tasks[index]
        self.placement_checked = False
        self.task["garment_name"] = spec["garment"]
        self.task["garment_type"] = spec["kind"]
        self.task["seed"] = int(spec.get("seed", 0))
        self.task.pop("train_variant", None)
        if self.practice_pool is not None and "train_variant" in spec:
            self.task["train_variant"] = spec["train_variant"]
        if spec.get("pose") is not None:
            self.task["initial_pose"] = list(spec["pose"])
        else:
            self.task.pop("initial_pose", None)
        if spec.get("reseed_garment_rng"):
            self.task["reseed_garment_rng"] = True
        else:
            self.task.pop("reseed_garment_rng", None)
        if self.practice_pool is not None:
            # A pool index may name a different garment in a later session.
            self.garment_id = hashlib.sha256(self.task["garment_name"].encode()).hexdigest()
            self.placement_id = self._placement_id(self.task.get("initial_pose"))

    def _placement_id(self, pose):
        # The simulator's reset pose is also available for seeded starts. Using
        # it puts a replay, a demo and an equivalent explicit pose in one group.
        # If the simulator supplies no pose, its deterministic seed identifies
        # the requested layout. Neither value is sent to the practice actor.
        layout = ("seed", self.task["seed"])
        if isinstance(pose, (list, tuple)) and len(pose) == 6 and all(
                type(x) in (float, int) and math.isfinite(x) for x in pose):
            layout = ("pose", [float(x) or 0.0 for x in pose])
        return placement_digest(self.task["garment_name"], layout, self.task.get("train_variant"))

    def _train_evidence(self, reason):
        digest = next(iter(self.submitted_digests)) if len(self.submitted_digests) == 1 else None
        owner, module, revision = (next(iter(self.submitted_sources))
                                   if len(self.submitted_sources) == 1 else (None, None, None))
        if not self.submitted_sources or not self.steps:
            kind = "partial" if self.trial_started_this_episode else "unused"
        elif len(self.submitted_sources) > 1 or len(self.submitted_digests - {None}) > 1:
            kind = "mixed"
        elif owner is None or (module is not None and module != "work.fold"):
            kind = "interactive"
        elif module is None or digest is None:
            kind = "unverified"
        elif self.trial_id != owner or reason not in ("success", "budget", "simulator_unstable"):
            # For example a policy that returned early, then the actor reset.
            kind = "partial"
        else:
            kind = "policy"
        return {"session_id": self.practice_session_id, "garment_id": self.garment_id,
                "placement_id": self.placement_id,
                "run_kind": kind, "control_digest": digest, "revision": revision if digest else None}

    def _attempts(self, index):
        past = sum(row["start_index"] == index for row in self.history)
        return past + int(self.episode_ended is None and self.start_index == index)

    def _starts_total(self):
        return len(self.tasks)

    def _can_retry_same_start(self):
        if self.ended or self.episode + 1 >= self.episodes:
            return False
        if not self.varied_starts:
            return True
        if self.episode_ended == "success" or self.start_index in self.starts_folded:
            return False
        return (self.start_attempt + 1) < self.max_attempts_per_start

    def _next_start_index(self):
        n = len(self.tasks)
        for offset in range(1, n + 1):
            candidate = (self.start_index + offset) % n
            if candidate not in self.starts_folded:
                return candidate
        return (self.start_index + 1) % n

    def _wait_for_reset(self, wanted, data):
        restarts = self.sim_restarts

        def ready():
            return (self.ended or self.episode > wanted
                    or (self.episode == wanted and (self.frame or self.episode_ended)))

        follow = data.get("follow_restarts") is True
        if not self.changed.wait_for(lambda: ready() or (follow and self.sim_restarts != restarts),
                                     self.reset_timeout):
            raise TimeoutError("the simulator did not start the requested episode")
        if self.episode > wanted:
            raise ValueError("the requested reset has already been superseded")
        if not ready():
            # Let the client open another bounded HTTP wait on this episode
            # while the watchdog starts a fresh simulator.
            return {"pending_reset_episode": wanted}
        requested = data.get("practice_start")
        if isinstance(requested, str) and self.archive:
            requested, _ = self.archive.replay(requested, self.tasks, self.demos)
        if requested is not None and requested != self.start_index:
            raise ValueError("a different start was already being loaded; retry the requested practice_start")
        if self.frame is None:
            return self.status()
        if self.steps:
            raise ValueError("the requested starting frame has already been consumed")
        return {**self.frame, "stall_seconds_left": self.timeout}

    def record(self, **event):
        self.log.write(json.dumps(dict(elapsed_s=monotonic()-self.start, **event)) + "\n")
        self.log.flush()

    def _schedule_video_encode(self, episode_idx):
        if not (self.encode_video and self.frames):
            return
        frame_dir = self.frames / f"episode-{episode_idx}"
        if not frame_dir.is_dir():
            return

        def _worker():
            try:
                encode_episode_frames(frame_dir, frame_every=self.frame_every)
            except Exception as exc:
                with self.changed:
                    if not getattr(self.log, "closed", False):
                        self.record(event="video_error", episode=episode_idx, error=repr(exc))

        t = Thread(target=_worker, daemon=True)
        t.start()
        self._encoders = [e for e in self._encoders if e.is_alive()]
        self._encoders.append(t)

    def wait_for_encoders(self, timeout=60):
        deadline = monotonic() + timeout
        for t in list(self._encoders):
            rem = max(0.0, deadline - monotonic())
            t.join(timeout=rem)
        self._encoders = [e for e in self._encoders if e.is_alive()]

    def finish_episode(self, reason, session_over=False):
        if self.episode_ended is None:
            self.episode_ended = reason
            if self.last_observation is not None and reason in ("success", "budget", "reset", "simulator_unstable"):
                # Preserve evidence of a usable episode even if the watchdog's next
                # poll is already waiting on the following garment.
                self.last_usable_episode = self.episode
            if reason == "success":
                self.starts_folded.add(self.start_index)
            if reason not in ("success", "budget"):
                self.last_observation = None
            self.pending.clear()
            self.frame = None
            self.reset_started_at = None
            self.record(event="episode_end", episode=self.episode,
                        start_index=self.start_index, start_attempt=self.start_attempt,
                        reason=reason, targets_issued=self.steps)
            row = {"episode": self.episode, "start_index": self.start_index,
                   "start_attempt": self.start_attempt, "steps": self.steps, "reason": reason,
                   "code": self.episode_digest[:10] if self.episode_digest else None}
            if self.practice_pool is not None:
                # Same labels the practice observation already shows; never the garment name.
                cur = self.tasks[self.start_index]
                row["category"] = cur["kind"]
                row["garment_index"] = cur["garment_index"]
                row.update(self._train_evidence(reason))
                if cur.get("demo") is not None:
                    row["demo"] = cur["demo"]
            if self.expose_checks and self.checks is not None:
                row["checks_passed"] = list(self.checks["passed"])
            # On restart exhaustion record the infrastructure failure in
            # the log, without adding an unusable start to the dataset.
            if self.archive and not (self.restart_requested and self.steps == 0):
                meta = self._record_trace(self.trace.publish, row, cur, self.scene)
                if meta:
                    self.archive.add(meta, cur, self.trace.folder)
            self.history.append(row)
            self.episode_digest = None
            self.final_checks, self.checks = self.checks, None
            self._schedule_video_encode(self.episode)
        elif session_over and self.episode_ended == "reset":
            # Surface simulator crashes/exits that happen mid-reset instead of
            # masking them behind the transient "reset" marker.
            self.episode_ended = reason
            self.last_observation = None
            self.reset_started_at = None
        if session_over:
            self.restarting_sim = False
        if self.ended is None and (session_over or self.episode + 1 >= self.episodes):
            self.ended = reason
            self.restarting_sim = False
            self.reset_started_at = None
            self.record(event="end", reason=reason, targets_issued=self.steps,
                        starts_folded=sorted(self.starts_folded))
        self.changed.notify_all()

    def finish(self, reason):
        self.finish_episode(reason, session_over=True)

    def _reject_placement(self, error):
        # No observation or action yet. Leave this episode open so the
        # supervisor can replay the exact same task on a fresh process.
        self.record(event="placement_rejected", episode=self.episode,
                    start_index=self.start_index, start_attempt=self.start_attempt,
                    reason=error)
        self.restart_requested = "simulator_invalid_placement"
        return {"stop": True}

    def _stop_if_unstable(self, joints):
        if not isinstance(joints, (list, tuple)) or len(joints) != 12:
            invalid = [{"index": None, "value": "expected 12 joint readings"}]
        else:
            invalid = [{"index": i, "value": str(x)} for i, x in enumerate(joints)
                       if type(x) not in (int, float) or not -MAX_JOINT_READING <= x <= MAX_JOINT_READING]
        if not invalid:
            return False
        self.trace.capture_warnings()
        self.trace.invalid = invalid
        self.record(event="instability", episode=self.episode, **self.trace.summary()["instability"])
        if self.steps or not self.guard_train:
            # Once an action has been issued, keep the attempt and its
            # diagnostics. Never play the rest of the chunk after divergence.
            self.finish_episode("simulator_unstable")
        if self.guard_train and not self.ended:
            self.restart_requested = "simulator_unstable"
        return True

    def status(self):
        reason = self.ended if (self.ended and self.episode_ended == "reset") else self.episode_ended
        info = {"done": True, "reason": reason, "targets_issued": self.steps,
                "episode": self.episode,
                "episodes_left": 0 if self.ended else self.episodes - self.episode - 1,
                "start_index": self.start_index, "start_attempt": self.start_attempt,
                "starts_total": self._starts_total(),
                "starts_folded": len(self.starts_folded),
                "can_retry_same_start": False if self.ended else self._can_retry_same_start()}
        if self.episode_ended in ("success", "budget") and self.last_observation is not None:
            info.update(self.last_observation)
        if self.practice_pool is not None:
            info["garment_id"] = self.garment_id
            info["placement_id"] = self.placement_id
        return info

    def _save_review_frame(self, snapshot):
        step = snapshot["step"]
        path = Path(self.review_dir.name, f"{step}.json.z")
        # Only the active, opt-in episode is retained. Compress losslessly so
        # the researcher can run its own perception on the original sensor data.
        payload = json.dumps(snapshot, separators=(",", ":")).encode()
        try:
            path.write_bytes(zlib.compress(payload, level=1))
        except OSError as error:
            self.review_error = f"recording stopped at step {step}: {error.strerror}"
            return
        self.last_review_step = step
        checks = snapshot.get("fold_checks")
        if checks is not None:
            self.review_scores[checks["scored_step"]] = checks

    def _review(self, data):
        if self.practice_pool is None or not self.expose_checks:
            raise ValueError("attempt review is available only in Train practice")
        if data.get("episode") != self.episode:
            raise ValueError("review belongs to a different episode")
        if data.get("record"):
            if self.steps or self.episode_ended or not self.frame:
                raise ValueError("enable review on the paused starting frame")
            if self.review_dir is None:
                self.review_dir = tempfile.TemporaryDirectory(prefix="fold-review-")
                self._save_review_frame(self.last_observation)
        if self.review_dir is None:
            raise ValueError("review recording was not enabled for this episode")
        step = data.get("step")
        if step is None:
            summary = {"episode": self.episode, "last_frame_step": self.last_review_step,
                       "scores": list(self.review_scores.values())}
            if self.review_error:
                summary["error"] = self.review_error
            return summary
        if type(step) is not int or not 0 <= step <= self.last_review_step:
            raise ValueError("no recorded camera frame at that step")
        path = Path(self.review_dir.name, f"{step}.json.z")
        return json.loads(zlib.decompress(path.read_bytes()))

    def handle(self, path, data, *, trial_id=None):
        with self.changed:
            # A killed shell cannot release its trial. Allow a new caller to take
            # over after the policy timeout, while a surviving runner can still
            # collect its final observation from an in-flight target chunk.
            expired = self.trial_id is not None and monotonic() >= self.trial_deadline
            if expired and trial_id is None and path in ("/actor/start_trial", "/actor/reset", "/actor/submit"):
                self.trial_id = self.trial_checkout = None
            if path == "/actor/end_trial":
                if trial_id is None:
                    raise ValueError("a trial URL is required")
                if trial_id == self.trial_id:
                    self.trial_id = self.trial_checkout = None
                return {}
            if trial_id is not None and trial_id != self.trial_id:
                raise ValueError("this practice trial has ended")
            if path == "/actor/start_trial":
                if self.practice_pool is None or not self.actor_reset_allowed:
                    raise ValueError("trial ownership is available only in Train practice")
                if self.trial_id is not None:
                    raise ValueError("a practice trial is already running")
                if not self.frame or data.get("frame") != self.frame["frame"] or self.steps:
                    raise ValueError("start a trial on the current paused starting frame")
                name = data.get("checkout")
                if name is not None:
                    if not isinstance(name, str) or not re.fullmatch(r"policy-[A-Za-z0-9_-]+", name):
                        raise ValueError("invalid practice checkout name")
                    if self.snapshot_store is None or self.work_dir is None:
                        raise ValueError("comparison checkouts require work verification")
                timeout = data["timeout"]
                if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout < 0:
                    raise ValueError("trial timeout must be finite and nonnegative")
                revision = data.get("revision")
                expected_digest = None
                if revision is not None:
                    if not name or not isinstance(revision, str) or not re.fullmatch(
                            r"(?:[0-9a-f]{40}|[0-9a-f]{64})", revision):
                        raise ValueError("a pinned revision requires a checkout and a full commit ID")
                    from .revisions import revision_control_digest
                    try:
                        expected_digest = revision_control_digest(self.work_dir, revision, read_as_user=self.work_user)
                    except (OSError, subprocess.SubprocessError) as exc:
                        raise ValueError("could not read the pinned commit in the practice repository") from exc
                module = data.get("module")
                if module is not None and not isinstance(module, str):
                    raise ValueError("trial module must be a name")
                if name is None and module == "work.fold" and self.snapshot_store is not None:
                    # Python may have imported these files before the first
                    # action. A concurrent edit must not certify the new code.
                    try:
                        files = control_files(self.work_dir, read_as_user=self.work_user)
                        expected_digest = control_digest(files) if files else None
                    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                        self.record(event="work_snapshot_error", error=repr(exc))
                self.trial_id = secrets.token_urlsafe(24)
                self.trial_checkout = name
                self.trial_module = module
                self.trial_revision = revision
                self.trial_expected_digest = expected_digest
                self.trial_started_this_episode = True
                self.trial_deadline = monotonic() + timeout + 5  # allow child startup and timeout cleanup
                return {"id": self.trial_id}
            if path == "/actor/observe":
                if "reset_episode" in data:
                    wanted = data["reset_episode"]
                    latest = self.episode + 1 if self.next_wanted else self.episode
                    if (trial_id is not None or not self.actor_reset_allowed or type(wanted) is not int
                            or not 0 <= wanted <= latest):
                        raise ValueError("an existing reset episode is required")
                    return self._wait_for_reset(wanted, data)
                # Preflight waits for the first observation before the actor
                # can request resets. Renew its HTTP wait on each recovery.
                restarts = self.sim_restarts
                follow = self.guard_train and data.get("follow_restarts") is True
                if not self.changed.wait_for(lambda: self.frame or self.episode_ended
                                              or (follow and self.sim_restarts != restarts), self.timeout):
                    raise TimeoutError("no simulator observation arrived")
                if self.frame is None and self.episode_ended is None:
                    return {"pending_observation": True}
                if self.frame is None:
                    obs = self.status()
                else:
                    waited = monotonic() - self.frame_at
                    obs = {**self.frame, "stall_seconds_left": round(self.timeout - waited, 1)}
                if not self.actor_reset_allowed:
                    return _evaluation_observation(obs)
                if self.trial_id is not None and monotonic() < self.trial_deadline:
                    obs["trial_active"] = True
                if trial_id is not None:
                    # These identify experiments in the researcher's ledger.
                    # The executable chooses its motions from sensor data.
                    obs.pop("garment_id", None)
                    obs.pop("placement_id", None)
                return obs
            if path == "/actor/dataset":
                if not self.actor_reset_allowed or not self.archive or trial_id is not None:
                    raise ValueError("recordings are only available to the Train researcher")
                if "pairs" in data:
                    for key in data["pairs"]:
                        index, _ = self.archive.replay(key, self.tasks, self.demos)
                        if self._attempts(index) + 2 > self.max_attempts_per_start:
                            raise ValueError("attempt limit would prevent paired replay")
                    return {}
                return self.archive.query(data)
            if path == "/actor/review":
                if not self.actor_reset_allowed:
                    raise ValueError("attempt review is available only in Train practice")
                return self._review(data)
            if path == "/actor/budget":
                # Reading the budget also works while a garment resets or an action is in flight.
                left = 0 if self.ended or not self.actor_reset_allowed else self.episodes - self.episode - 1
                return {"episodes_left": left}
            if path == "/actor/history":
                if not self.actor_reset_allowed:
                    return {"episodes": []}
                return {"episodes": [dict(row) for row in self.history]}
            if path == "/actor/trail":
                # The simulator clears the trail on every new episode.
                return {"frames": [dict(entry) for entry in self.trail]}
            if path == "/actor/demo":
                if not self.actor_reset_allowed:
                    raise ValueError("demonstrations are available only in Train practice")
                cat, idx, number = data.get("category"), data.get("garment_index"), data.get("demo", 0)
                found = self.demos.get(cat) if isinstance(cat, str) else None
                if (found is None or type(idx) is not int or type(number) is not int
                        or not 0 <= idx < len(found) or not 0 <= number < len(found[idx])):
                    raise ValueError("no such demonstration; spec()['demos'] lists how many each garment has")
                return {"category": cat, "garment_index": idx, "demo": number,
                        "actions": found[idx][number]["actions"]}
            if path == "/actor/spec":
                spec = {"action_budget": self.budget, "episodes": self.episodes,
                        "starts": self._starts_total(), "varied_starts": self.varied_starts,
                        "max_attempts_per_start": (self.max_attempts_per_start
                                                   if self.varied_starts else self.episodes),
                        "max_chunk": MAX_CHUNK,
                        "stall_timeout_s": self.timeout, "cameras": ["top", "left", "right"],
                        "scene": self.scene}
                if not self.actor_reset_allowed:
                    if self.scene is not None:
                        spec["scene"] = {k: v for k, v in self.scene.items() if k in EVAL_SCENE_FIELDS}
                    return dict(spec, episodes=1, starts=1, varied_starts=False, max_attempts_per_start=1)
                if self.practice_pool is not None:
                    spec["practice_pool"] = {k: len(v) for k, v in self.practice_pool.items()}
                    if self.train_variation != "off" and trial_id is None:
                        spec["train_variation"] = self.train_variation
                    if self.demos:
                        # Steps in each demonstration, by category then garment_index.
                        spec["demos"] = {cat: [[len(d["actions"]) for d in found] for found in by_garment]
                                         for cat, by_garment in self.demos.items()}
                return spec
            if path == "/actor/reset":
                if self.trial_id is not None:
                    raise ValueError("a practice trial is already running")
                if not self.actor_reset_allowed:
                    raise ValueError("resets are disabled during this evaluation episode")
                practice_start = data.get("practice_start")
                mode = data.get("variation")
                if mode is not None:
                    if (self.train_variation == "off" or mode not in MODES or
                            (mode == "shape" and self.train_variation != "shape")):
                        raise ValueError("variation is not enabled for that mode")
                    if data.get("same_start") or practice_start is not None or data.get("demo") is not None:
                        raise ValueError("variation requires a fresh Train start")
                restored = None
                if isinstance(practice_start, str) and self.archive:
                    practice_start, restored = self.archive.replay(practice_start, self.tasks, self.demos)
                    data = dict(data, practice_start=practice_start)
                if practice_start is not None:
                    if self.practice_pool is None:
                        raise ValueError("practice_start is available only in Train practice")
                    if type(practice_start) is not int or not 0 <= practice_start < len(self.tasks) + int(restored is not None):
                        raise ValueError("practice_start must be an existing start_index from this session")
                    if data.get("same_start") or any(
                            data.get(k) is not None for k in ("category", "garment_index", "demo", "pose")):
                        raise ValueError("practice_start selects both garment and position; use it on its own")
                if self.ended:
                    raise ValueError("no episodes left in this session")
                # If a reset or simulator restart is already in flight and has not
                # delivered frame 0 yet, wait for it instead of burning another episode.
                if self.next_wanted:
                    return self._wait_for_reset(self.episode + 1, data)
                if self.started and self.episode_ended is None and self.steps == 0 and self.frame is None:
                    return self._wait_for_reset(self.episode, data)
                if self.episode + 1 >= self.episodes:
                    raise ValueError("no episodes left in this session")
                replay = None
                if practice_start is not None:
                    attempts = self._attempts(practice_start)
                    if attempts >= self.max_attempts_per_start:
                        raise ValueError(f"attempt limit ({self.max_attempts_per_start}) reached for start {practice_start}")
                    replay = (practice_start, attempts)
                same_start = bool(data.get("same_start", False))
                category = data.get("category")
                garment_index = data.get("garment_index")
                pose = data.get("pose")
                demo = data.get("demo")
                if demo is not None:
                    if self.practice_pool is None or same_start:
                        raise ValueError("demo= needs a practice-pool session and cannot combine with same_start=True")
                    demo_cat = self.tasks[self.start_index]["kind"] if category is None else str(category)
                    demo_idx = (self.tasks[self.start_index]["garment_index"]
                                if garment_index is None and category is None else garment_index)
                    found = self.demos.get(demo_cat)
                    if (found is None or type(demo_idx) is not int or type(demo) is not int
                            or not 0 <= demo_idx < len(found) or not 0 <= demo < len(found[demo_idx])):
                        raise ValueError("no such demonstration; spec()['demos'] lists how many each garment has")
                    category, garment_index = demo_cat, demo_idx
                if pose is not None:
                    if not self.choose_pose:
                        raise ValueError("this session does not let the actor place the garment")
                    if not isinstance(pose, list) or len(pose) != 6 or not all(
                            type(x) in (int, float) and math.isfinite(x) for x in pose):
                        raise ValueError("a pose is six finite numbers: x, y, z, roll, pitch, yaw")
                if category is not None or garment_index is not None:
                    if self.practice_pool is None:
                        raise ValueError("this session does not allow switching garment categories")
                    if same_start:
                        raise ValueError("cannot combine same_start=True with category or garment_index")
                    chosen_cat = self.tasks[self.start_index]["kind"] if category is None else str(category)
                    if chosen_cat not in self.practice_pool:
                        raise ValueError(
                            f"unknown category {chosen_cat!r}; expected one of {sorted(self.practice_pool)}"
                        )
                    if garment_index is not None:
                        if type(garment_index) is not int or not (0 <= garment_index < len(self.practice_pool[chosen_cat])):
                            raise ValueError(
                                f"garment_index must be an int in 0..{len(self.practice_pool[chosen_cat]) - 1}"
                            )
                    self.next_practice_request = (chosen_cat, garment_index, demo, mode)
                elif self.practice_pool is not None and not same_start:
                    self.next_practice_request = (self.tasks[self.start_index]["kind"], None, None, mode)
                else:
                    self.next_practice_request = None
                if same_start and self.varied_starts:
                    if self.episode_ended == "success" or self.start_index in self.starts_folded:
                        raise ValueError("this start is already folded; call reset() to move to the next start")
                    if self.start_attempt + 1 >= self.max_attempts_per_start:
                        raise ValueError(
                            f"attempt limit ({self.max_attempts_per_start}) reached for start "
                            f"{self.start_index}; call reset() to move to the next start"
                        )
                if restored and practice_start == len(self.tasks):
                    self.tasks.append(restored)
                self.next_pose = pose
                self.next_same_start = same_start
                self.next_practice_start = replay
                wanted = self.episode + 1
                self.finish_episode("reset")
                self.next_wanted = True
                self.changed.notify_all()
                return self._wait_for_reset(wanted, data)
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
                if self.trial_id is not None and trial_id is None:
                    raise ValueError("submit using the active practice trial URL")
                if "practice_checkout" in data:
                    raise ValueError("select the checkout when starting a revision trial")
                checkout_name = self.trial_checkout
                digest = None
                live_policy = trial_id is not None and checkout_name is None and self.trial_module == "work.fold"
                expected = self.trial_expected_digest if trial_id is not None else None
                if self.snapshot_store is not None and (not live_policy or expected is not None):
                    try:
                        digest = self.snapshot_store.record(
                            self.work_dir.parent if checkout_name else self.work_dir,
                            episode=self.episode,
                            step=self.steps,
                            read_as_user=self.work_user,
                            allow_empty=checkout_name is None,
                            subdirs=("scratch", checkout_name, "work") if checkout_name else (),
                            **({"expected_digest": expected} if expected is not None else {}),
                        )
                    except ChangedControlFiles as exc:
                        # A live process may still have the earlier Python loaded.
                        # Keep its action, but never verify the edit on disk.
                        if checkout_name:
                            raise ValueError("could not verify practice checkout control files") from exc
                        self.submitted_digests.add(exc.digest)
                        self.record(event="work_changed_during_trial", episode=self.episode,
                                    step=self.steps, expected=expected, observed=exc.digest)
                    except Exception as exc:
                        self.record(event="work_snapshot_error", error=repr(exc))
                        if checkout_name:
                            raise ValueError("could not verify practice checkout control files") from exc
                    else:
                        if checkout_name and not digest:
                            raise ValueError("no control files found in practice checkout")
                        if digest:
                            self.record(event="work_verified", episode=self.episode,
                                        step=self.steps, digest=digest)
                self.episode_digest = digest
                if self.practice_pool is not None:
                    source = (trial_id, self.trial_module, self.trial_revision) if trial_id else (None, None, None)
                    self.submitted_sources.add(source)
                    self.submitted_digests.add(digest)
                    if live_policy:
                        self.submitted_digests.add(expected)
                self.record(event="submit", frame=self.frame["frame"], targets=rows)
                self.pending.extend(rows)
                self.frame = None
                self.changed.notify_all()
                return {"accepted": len(rows)}

            if path == "/launch_config":
                return {**self.task, "budget": self.budget}
            if path == "/sim_health":
                awaiting = None
                if (
                    self.started
                    and not self.ended
                    and self.episode_ended is None
                    and self.steps == 0
                    and self.frame is None
                    and self.reset_started_at is not None
                ):
                    awaiting = round(monotonic() - self.reset_started_at, 1)
                return {
                    "ended": self.ended,
                    "started": self.started,
                    "connected": self.session is not None,
                    "last_usable_episode": self.last_usable_episode,
                    "episode": self.episode,
                    "steps": self.steps,
                    "episode_ended": self.episode_ended,
                    "restarting": self.restarting_sim,
                    "restart_requested": self.restart_requested,
                    "awaiting_first_frame_s": awaiting,
                }
            if path == "/sim_restarting":
                if self.ended:
                    return {"ended": self.ended, "restarting": False}
                self.sim_restarts += 1
                self.restart_requested = None
                self.placement_checked = False
                reason = data.get("reason") or "simulator_restarting"
                self.record(event="sim_restarting", episode=self.episode,
                            start_index=self.start_index, start_attempt=self.start_attempt,
                            steps=self.steps, reason=reason)
                self.session = None
                self.pending.clear()
                self.frame = None
                self.frame_at = None
                if self.started and self.episode_ended is None and self.steps == 0:
                    # Stalled/crashed during garment switch or reset before frame 0:
                    # replay this exact episode on the fresh simulator without losing a slot.
                    self.last_observation = None
                    self.trace = self._new_trace()
                    self.checks = None
                    self.restarting_sim = True
                    self.reset_started_at = None
                elif self.started and self.episode_ended is None:
                    # Crashed mid-episode: end only this episode so remaining episodes stay usable.
                    self.finish_episode(reason)
                    self.restarting_sim = False
                self.changed.notify_all()
                return {
                    "restarting": not bool(self.ended),
                    "replay_episode": self.restarting_sim,
                    "episode": self.episode,
                    "ended": self.ended,
                }
            if path == "/sim_exited":
                self.finish(data.get("reason") or "simulator_exited")
                return {}

            session = data.get("session_id", "default")
            generation = self.sim_restarts
            if self.session is not None and session != self.session:
                raise ValueError("bridge already assigned to another simulator")
            if path == "/ping":
                return {}
            # LeHome ignores /reset's reply and can immediately send /infer
            # and /next_task. Quarantine this process until the supervisor
            # kills it and acknowledges the restart under the same lock.
            if self.restart_requested:
                if path == "/next_task":
                    return {"shutdown": True}
                if path in ("/reset", "/infer", "/update_check_status"):
                    return {"stop": True}
            if path == "/next_task":
                self.session = session  # May block below while the actor chooses a new start.
                if self.restarting_sim:
                    if self.ended:
                        return {"shutdown": True}
                    self.restarting_sim = False
                    self.started = True
                    self.reset_started_at = monotonic()
                    self.record(event="start", episode=self.episode,
                                start_index=self.start_index, start_attempt=self.start_attempt,
                                task=self.task, budget=self.budget, restarted=True)
                    return self.task
                if self.started:
                    self.finish_episode("budget" if self.steps == self.budget else "simulator_ended")
                    # The simulator waits here, between episodes, until the actor
                    # asks for the next one.
                    if not self.changed.wait_for(
                            lambda: self.ended or self.next_wanted or self.sim_restarts != generation,
                            self.timeout):
                        self.finish("actor_timeout")
                    if self.ended or self.sim_restarts != generation:
                        return {"shutdown": True}
                    self.episode += 1
                    self.trace = self._new_trace()
                    self.steps = 0
                    self.submitted_sources.clear()
                    self.submitted_digests.clear()
                    self.trial_started_this_episode = False
                    if self.review_dir is not None:
                        self.review_dir.cleanup()
                        self.review_dir = None
                        self.review_scores.clear()
                        self.last_review_step = -1
                        self.review_error = None
                    self.trail = []
                    self.episode_ended = None
                    self.last_observation = None
                    self.next_wanted = False
                    self.task["ep_idx"] = self.episode
                    if self.practice_pool is not None:
                        if self.next_practice_start is not None:
                            self.start_index, self.start_attempt = self.next_practice_start
                            self.next_practice_start = None
                        elif self.next_same_start:
                            self.start_attempt += 1
                        else:
                            default = (self.tasks[self.start_index]["kind"], None, None, None)
                            req_cat, req_idx, req_demo, mode = self.next_practice_request or default
                            pool = self.practice_pool[req_cat]
                            if req_idx is None:
                                req_idx = self.practice_cursors[req_cat]
                            if req_demo is None:
                                self.practice_cursors[req_cat] = (req_idx + 1) % len(pool)
                            self.tasks.append(self._make_practice_task(req_cat, req_idx, req_demo, mode))
                            self.start_index = len(self.tasks) - 1
                            self.start_attempt = 0
                        self._apply_task(self.start_index)
                        self.next_practice_request = None
                    elif self.varied_starts:
                        if self.next_same_start:
                            self.start_attempt += 1
                        else:
                            self.start_index = self._next_start_index()
                            self.start_attempt = 0
                        self._apply_task(self.start_index)
                    else:
                        self.start_attempt += 1
                        self._apply_task(0)
                        if self.choose_pose:
                            self.task["initial_pose"] = self.next_pose
                    self.next_same_start = False
                self.started = True
                self.reset_started_at = monotonic()
                self.record(event="start", episode=self.episode,
                            start_index=self.start_index, start_attempt=self.start_attempt,
                            task=self.task, budget=self.budget)
                return self.task
            if not self.started:
                raise ValueError("simulator must request a task first")
            if path == "/reset":
                if data.get("train_variant") != self.task.get("train_variant"):
                    raise ValueError("simulator did not confirm the requested Train variation")
                if self.guard_train:
                    error = data.get("placement_error", "missing_placement_check")
                    if error is not None:
                        return self._reject_placement(error)
                    self.placement_checked = True
                if self.practice_pool is not None:
                    garment_info = data.get("garment_info") or {}
                    poses = garment_info.get("object_initial_pose") if isinstance(garment_info, dict) else None
                    if isinstance(poses, dict) and poses.get("Garment") is not None:
                        self.placement_id = self._placement_id(poses["Garment"])
                self.record(event="reset", episode=self.episode,
                            start_index=self.start_index, start_attempt=self.start_attempt,
                            garment_info=data.get("garment_info"),
                            augmentation_info=data.get("augmentation_info"))
                return {}
            if path in ("/infer", "/update_check_status"):
                if self.guard_train:
                    if self.episode_ended:
                        return {"stop": True}
                    if not self.placement_checked:
                        return self._reject_placement("missing_placement_check")
                    # Validate before counting a frame, saving a score, or
                    # accepting success on LeHome's separate final callback.
                    if self._stop_if_unstable(data.get("observation.state")):
                        return {"stop": True}
                names = dict(check_status="check_status", check_distances="check_distances",
                             joints="observation.state", effort="joint_effort")
                seen = {name: data[key] for name, key in names.items() if key in data}
                if seen:
                    self.record(event="progress", step=self.steps, **seen)
                if "check_status" in seen and self.episode_ended is None:
                    count = official_conditions(len(seen["check_status"]))
                    self.checks = {"passed": [bool(x) for x in seen["check_status"]][:count],
                                   "distances": [float(x) for x in seen.get("check_distances") or []][:count],
                                   "scored_step": (self.steps if path == "/update_check_status"
                                                   else scored_step(self.steps))}
                    self.trace.scores[self.checks["scored_step"]] = self.checks
            if path == "/update_check_status":
                if self.expose_checks and self.checks is not None and self.last_observation is not None:
                    self.last_observation["fold_checks"] = self.checks
                if self.review_dir is not None and self.checks is not None:
                    self.review_scores[self.checks["scored_step"]] = self.checks
                self.finish_episode("success")
                return {}
            if path != "/infer":
                raise ValueError("unknown endpoint")
            self.reset_started_at = None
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
            if not self.guard_train and self._stop_if_unstable(joints):
                return {"stop": True}
            snapshot = {
                "step": self.steps,
                "joints": joints,
                "images": {name: data[f"observation.images.{name}_rgb"]
                           for name in ("top", "left", "right")},
                "depth": data.get("top_depth"),
                "wrist_cameras": data.get("wrist_cameras"),
            }
            if self.expose_effort:
                snapshot["effort"] = data.get("joint_effort")
            if self.expose_checks and self.checks is not None:
                snapshot["fold_checks"] = self.checks
            if self.steps % TRAIL_EVERY == 0 and (not self.trail or self.trail[-1]["step"] != self.steps):
                self.trail.append({"step": self.steps, "image": snapshot["images"]["top"]})
            if self.review_dir is not None and self.review_error is None:
                self._save_review_frame(snapshot)
            self._record_trace(self.trace.observe, snapshot, self.scene)
            self.last_observation = snapshot
            if (self.checks is not None and len(data.get("check_status") or []) > len(self.checks["passed"])
                    and all(self.checks["passed"])):
                # The simulator is still waiting on conditions the competition does not test.
                self.finish_episode("success")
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
                    "start_index": self.start_index, "start_attempt": self.start_attempt,
                    "starts_total": self._starts_total(),
                    "starts_folded": len(self.starts_folded),
                    "can_retry_same_start": self._can_retry_same_start(),
                    "remaining": self.budget - self.steps,
                    **snapshot,
                }
                if self.practice_pool is not None:
                    cur = self.tasks[self.start_index]
                    self.frame["garment_id"] = self.garment_id
                    self.frame["placement_id"] = self.placement_id
                    self.frame["practice_category"] = cur["kind"]
                    self.frame["practice_garment_index"] = cur["garment_index"]
                    if cur.get("demo") is not None:
                        self.frame["practice_demo"] = cur["demo"]
                self.frame_at = monotonic()
                self.changed.notify_all()
                if not self.changed.wait_for(
                        lambda: self.pending or self.episode_ended or self.sim_restarts != generation,
                        self.timeout):
                    self.finish("actor_timeout")
                if self.episode_ended or self.sim_restarts != generation:
                    return {"stop": True}
            self.steps += 1
            action = self.pending.popleft()
            self.trace.targets.append(action)
            return {"actions": action}


def server_for(session, port):
    simulator_prefix = "/sim/" + secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            path = self.path
            trial_id = None
            if path.startswith("/trial/"):
                trial_id, _, route = path[len("/trial/"):].partition("/")
                path = "/" + route
            if path in ("/actor/observe", "/actor/submit", "/actor/spec", "/actor/reset", "/actor/history", "/actor/budget",
                        "/actor/demo", "/actor/dataset", "/actor/trail", "/actor/review", "/actor/start_trial", "/actor/end_trial"):
                route = path
            elif trial_id is None and path.startswith(simulator_prefix + "/"):
                route = path[len(simulator_prefix):]
            else:
                self.send_error(403)
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                result = session.handle(route, body, trial_id=trial_id)
                status = 200
            except (KeyError, ValueError, TypeError, TimeoutError) as exc:
                status, result = 400, {"error": str(exc)}
            payload = json.dumps(result).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            try:
                self.wfile.write(payload)
            except BrokenPipeError:
                pass

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    server.simulator_url = f"http://127.0.0.1:{server.server_port}{simulator_prefix}"
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--garment")
    parser.add_argument("--kind", default="top_long")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+", metavar="S",
                        help="varied per-episode random seeds for --garment (uses LeHome's full pose distribution)")
    parser.add_argument("--tasks", type=Path,
                        help="JSON list of task dicts ({garment, kind, seed, pose?}) instead of --garment")
    parser.add_argument("--practice-pool", type=Path,
                        help="JSON train split ({garments: {kind: [garment, ...]}}) allowing agent-chosen category switches")
    parser.add_argument("--train-variation", choices=MODES, default="off",
                        help="seeded garment variation on fresh Train starts only")
    parser.add_argument("--seed-base", type=int, default=100,
                        help="starting practice seed for --practice-pool (stays in seed_base..seed_base+799)")
    parser.add_argument("--budget", type=int, default=600, help="actions per episode")
    parser.add_argument("--episodes", type=int, default=1,
                        help="episodes the actor may run")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--frames", type=Path, help="save the overhead view here every few steps")
    parser.add_argument("--frame-every", type=int, default=5)
    parser.add_argument("--encode-video", action="store_true",
                        help="encode each episode's PNG frames into an MP4 on completion and delete raw PNGs")
    parser.add_argument("--work-dir", type=Path,
                        help="actor work/ directory to snapshot on /actor/submit for verified-code enforcement")
    parser.add_argument("--work-user", default=None,
                        help="optional OS user to read --work-dir via sudo -n -u")
    parser.add_argument("--verified-snapshots", type=Path,
                        help="evaluator directory storing verified work/ snapshots")
    parser.add_argument("--expose-checks", action="store_true",
                        help="practice only: add the scorer's per-condition flags and distances "
                             "to actor observations and history (never use for evaluation)")
    parser.add_argument("--expose-effort", action="store_true",
                        help="diagnosis only: add joint motor torque, which the official observation lacks")
    parser.add_argument("--demos", type=Path,
                        help="practice only: JSON {kind: {garment: [{pose, actions}, ...]}} of the organizers' "
                             "demonstrations for --practice-pool garments, replayable by the actor")
    parser.add_argument("--timeout", type=float, default=500,
                        help="seconds the simulator waits for the actor before the session ends")
    parser.add_argument("--pose", type=float, nargs="+", metavar="N",
                        help="garment start(s) as x y z roll pitch yaw, instead of the start the "
                             "seed draws: six numbers for a fixed start, or 6*N for N varied starts")
    parser.add_argument("--max-attempts-per-start", type=int, default=3,
                        help="maximum attempts on the same start when varied starts are given")
    parser.add_argument("--choose-pose", action="store_true",
                        help="diagnosis only: let the actor place the garment at each reset")
    args = parser.parse_args()
    if args.budget <= 0 or args.episodes <= 0 or args.max_attempts_per_start <= 0:
        parser.error("--budget, --episodes and --max-attempts-per-start must be positive")
    if not args.tasks and not args.garment and not args.practice_pool:
        parser.error("provide --garment, --tasks, or --practice-pool")
    tasks = None
    poses = None
    practice_pool = None
    if args.practice_pool:
        raw_pool = json.loads(args.practice_pool.read_text())
        if isinstance(raw_pool, dict) and isinstance(raw_pool.get("garments"), dict):
            practice_pool = raw_pool["garments"]
        elif isinstance(raw_pool, dict):
            practice_pool = {k: v for k, v in raw_pool.items() if isinstance(v, list)}
        if not practice_pool:
            parser.error("--practice-pool must be a non-empty {category: [garment, ...]} JSON")
    elif args.tasks:
        raw_tasks = json.loads(args.tasks.read_text())
        if not isinstance(raw_tasks, list) or not raw_tasks:
            parser.error("--tasks must be a non-empty JSON list")
        tasks = []
        for entry in raw_tasks:
            item = {"garment": entry["garment"], "kind": entry["kind"],
                    "seed": int(entry.get("seed", 0))}
            if entry.get("pose") is not None:
                item["pose"] = list(entry["pose"])
            else:
                item["reseed_garment_rng"] = True
            tasks.append(item)
    elif args.seeds:
        tasks = [{"garment": args.garment, "kind": args.kind, "seed": s,
                  "reseed_garment_rng": True} for s in args.seeds]
    elif args.pose:
        if len(args.pose) % 6 != 0:
            parser.error("--pose takes a multiple of six numbers")
        poses = [args.pose[i:i + 6] for i in range(0, len(args.pose), 6)]
    args.log.parent.mkdir(parents=True, exist_ok=True)
    os.umask(0o077)
    with args.log.open("x") as log:
        session = Session(args.garment or (tasks[0]["garment"] if tasks else None),
                          args.kind if not tasks else tasks[0]["kind"],
                          args.seed, args.budget, log,
                          episodes=args.episodes, frames=args.frames,
                          frame_every=args.frame_every, encode_video=args.encode_video,
                          timeout=args.timeout,
                          choose_pose=args.choose_pose,
                          poses=poses, tasks=tasks,
                          practice_pool=practice_pool,
                          train_variation=args.train_variation,
                          seed_base=args.seed_base,
                          max_attempts_per_start=args.max_attempts_per_start,
                          work_dir=args.work_dir,
                          work_user=args.work_user,
                          verified_snapshots=args.verified_snapshots,
                          expose_checks=args.expose_checks,
                          expose_effort=args.expose_effort,
                          experience=args.log.parent / "experience" if practice_pool else None,
                          prior_experience=os.environ.get("LAUNDRY_PRIOR_EXPERIENCE"),
                          demos=json.loads(args.demos.read_text()) if args.demos else None)
        with server_for(session, args.port) as server:
            url_file = args.log.with_suffix(args.log.suffix + ".sim-url")
            with url_file.open("x") as output:
                output.write(server.simulator_url + "\n")
            print(f"Listening on http://127.0.0.1:{server.server_port}", flush=True)
            def _on_term(signum, frame):
                Thread(target=server.shutdown, daemon=True).start()
            signal.signal(signal.SIGTERM, _on_term)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                with session.changed:
                    session.finish("operator_interrupted")
            finally:
                with session.changed:
                    if session.ended is None:
                        session.finish("bridge_shutdown")
                if session.review_dir is not None:
                    session.review_dir.cleanup()
                session.wait_for_encoders()
                url_file.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
