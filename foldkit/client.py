import json
import os
from contextlib import contextmanager, nullcontext
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


class Robot:
    """A terminal client. Separate invocations can observe the same paused turn."""

    def __init__(self, url=None):
        self.url = (url or os.environ.get("LAUNDRY_URL", "http://127.0.0.1:8765")).rstrip("/")
        self._scene = None

    def _post(self, path, body):
        request = Request(self.url + path, json.dumps(body).encode(),
                          {"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=560) as response:
                return json.load(response)
        except HTTPError as error:
            raise RuntimeError(error.read().decode()) from error

    def observe(self):
        """Current paused frame, with each gripper's modelled pose and the time left."""
        while True:
            obs = self._post("/actor/observe", {"follow_restarts": True})
            if not obs.get("pending_observation"):
                return self._annotate(obs)

    def reset(self, same_start=False, category=None, garment_index=None, demo=None, practice_start=None,
              *, variation=None):
        """Abandon this episode and start the next.

        When starts vary across episodes, reset() advances to the next start and
        reset(same_start=True) retries the current start (up to the per-start
        attempt cap, and never after a fold has succeeded on that start).
        In multi-garment practice sessions (see spec()["practice_pool"]), pass
        category="pant_short"|"pant_long"|"top_short"|"top_long" (and optional
        garment_index) to switch garments in place with a fresh random pose.
        Where spec()["demos"] exists, demo=k lays that garment where its k-th
        demonstration was recorded, ready for the rows from demo().
        practice_start=i replays a Train start_index from this session.
        In a varied Train session, variation="off" chooses a fresh original.
        Returns the new episode's first frame. Raises if no episodes are left.
        """
        body = {"follow_restarts": True}
        if same_start:
            body["same_start"] = True
        if category is not None:
            body["category"] = category
        if garment_index is not None:
            body["garment_index"] = garment_index
        if demo is not None:
            body["demo"] = demo
        if practice_start is not None:
            body["practice_start"] = practice_start
        if variation is not None:
            body["variation"] = variation
        obs = self._post("/actor/reset", body)
        while "pending_reset_episode" in obs:
            # Recovery may take more than one HTTP timeout. Observing the
            # requested episode cannot accidentally allocate another placement.
            obs = self._post("/actor/observe", {"reset_episode": obs["pending_reset_episode"],
                                                "practice_start": practice_start, "follow_restarts": True})
        return self._annotate(obs)

    @staticmethod
    def _work_dir():
        cwd = Path.cwd().resolve()
        if cwd.name == "work" and (cwd / ".git").exists():
            return cwd
        if (cwd / "work" / ".git").exists():
            return cwd / "work"
        return Path(__file__).resolve().parent.parent / "work"

    def _session_info(self):
        session = Path(__file__).resolve().parent.parent / "session.json"
        if not session.is_file():
            session = self._work_dir().parent / "session.json"
        return json.loads(session.read_text()) if session.is_file() else {}

    def budget(self):
        """Remaining seconds, new episodes, model calls and estimated USD. None means unknown."""
        from .budget import remaining_budget
        episode = self._post("/actor/budget", {})
        return remaining_budget(self._session_info(), episode["episodes_left"])

    def _annotate(self, obs):
        if obs.get("joints"):
            if obs.get("effort"):
                obs["gripper_load"] = {"left": obs["effort"][5], "right": obs["effort"][11]}
            obs["grippers"] = {arm: self.fk(obs["joints"], arm)["position"]
                               for arm in ("left", "right")}
            try:
                obs["grippers_world"] = {arm: self.to_world(arm, obs["grippers"][arm])
                                         for arm in ("left", "right")}
            except RuntimeError:
                pass  # no scene calibration from this simulator
        deadline = self._session_info().get("deadline_unix")
        if deadline is not None:
            obs["session_seconds_left"] = round(max(0, deadline - time.time()), 1)
        return obs

    def spec(self):
        """Fixed facts about this robot and episode: limits, units, frames, budgets."""
        from .kinematics import ARM_JOINTS, ARM_LIMITS
        facts = self._post("/actor/spec", {})
        scene = facts.get("scene") or {}
        gripper = (scene.get("left_joint_limits") or [None] * 6)[5]
        return {
            **facts,
            "action": "12 absolute joint position targets in radians, left arm then right",
            "arm_joint_order": ARM_JOINTS + ["gripper"],
            "arm_joint_limits_rad": dict(zip(ARM_JOINTS, ARM_LIMITS)),
            "gripper_limits_rad": gripper,
            "frames": "The world frame is in metres with z up. Each arm also has its own base "
                      "frame; kinematics and IK goals for an arm are in that arm's base frame. "
                      "to_world and to_base convert between them.",
            "top_camera": "640x480 pinhole. scene.top_camera_intrinsics is the 3x3 pixel "
                          "matrix. Camera axes are x right, y down, z forward. Depth is metres "
                          "along the view axis.",
            "kinematics": "Model of the arm from its URDF. It ignores collisions, the table, "
                          "the cloth and actuator lag. The arm has five joints, so a goal can "
                          "fix position, tilt from vertical and wrist roll, and nothing more.",
        }

    def history(self):
        """Every finished episode of this session, in order, as the bridge recorded it.

        Each row has episode, start_index, start_attempt, steps, reason (`success`,
        `reset`, `budget`, ...) and code (a short digest of the work/ control files
        that last ran in it, None if nothing was submitted). Practice-pool sessions
        add category, garment_index and demo (when the start came from a
        demonstration), run_kind, garment_id, placement_id and execution
        provenance. Practice checks_passed holds the final scorer flags.
        The running episode is not listed.
        """
        return self._post("/actor/history", {})["episodes"]

    def demo(self, category, garment_index, demo=0):
        """Rows of one of the organizers' demonstrations: a person folding this garment.

        Practice only, where spec()["demos"] lists the steps in each. The rows are
        12 joint targets per step, as submit() takes them. They fold the garment
        only from the start reset(category=..., garment_index=..., demo=...) lays out.
        """
        return self._post("/actor/demo", {"category": category, "garment_index": garment_index,
                                          "demo": demo})["actions"]

    def trail(self):
        """Overhead frames kept every 60 steps of the current or last episode: [{"step", "image"}]."""
        return self._post("/actor/trail", {})["frames"]

    def dataset(self, **filters):
        """Query archived Train attempts, including completed episodes in this session."""
        import base64
        from .experience import Dataset, Episode
        def read(key, file):
            payload = self._post("/actor/dataset", {"id": key, "file": file})
            return base64.b64decode(payload["payload"])
        rows = self._post("/actor/dataset", {})["episodes"]
        return Dataset(Episode(row, read) for row in rows).select(**filters)

    def regression(self, baseline, candidate, recordings):
        """Run both revisions on each selected historical Train start, charging ordinary episodes."""
        from .revisions import resolve_policy_revision
        baseline = resolve_policy_revision(self._work_dir(), baseline)
        candidate = resolve_policy_revision(self._work_dir(), candidate)
        recordings = list(recordings)
        ids = {ep.meta["placement_id"] for ep in recordings}
        if not recordings or len(ids) != len(recordings):
            raise ValueError("choose one recording per distinct Train placement")
        if 2*len(ids) > self.observe()["episodes_left"]:
            raise ValueError("insufficient episodes for the regression suite")
        self._post("/actor/dataset", {"pairs": [ep.meta["id"] for ep in recordings]})
        for ep in recordings:
            old = self.trial(revision=baseline, practice_start=ep.meta["id"])
            if old.get("placement_id") != ep.meta["placement_id"]:
                raise RuntimeError("recorded Train placement changed")
            new = self.trial(revision=candidate, practice_start=old["start_index"])
            if new.get("placement_id") != old["placement_id"]:
                raise RuntimeError("paired Train placement changed")
            yield {"baseline": old, "candidate": new}

    def record_review(self):
        """Enable lossless recording on the paused first frame of a Train attempt."""
        obs = self.observe()
        return self._post("/actor/review", {"episode": obs["episode"], "record": True})

    def review(self, episode, step=None):
        """Read a Train recording's score timeline or one original sensor frame."""
        return self._post("/actor/review", {"episode": episode, "step": step})

    def trial(self, category=None, garment_index=None, same_start=False, module="work.fold",
              montage=None, timeout=None, review=False, *, revision=None, practice_start=None, start_frame=None):
        """Run one whole attempt of ``python -m module`` and report how it went.

        Starts a new episode unless the current one is untouched and nothing else
        was asked for, runs the module as the verifier does (a separate process,
        no arguments), then reads the result. Returns reason (`success`, `budget`,
        ..., or `not_finished` when the module returned with the episode still
        open), steps, returncode, the ends of stdout and stderr, the practice
        labels, `episodes_left`, `session_seconds_left` (when available), and in
        practice the final fold_checks and budget (also printed to stderr). montage="scratch/x.png"
        also writes the overhead view every 60 steps plus the final frame, left
        to right then top to bottom, as one image. The module is stopped after
        timeout seconds; left as None, that is long enough for a full-length
        attempt (about 5 minutes at a 600-step budget).
        In Train practice, revision runs a committed work/ version in its own
        temporary workspace. practice_start reuses a start_index from this session.
        start_frame runs only on that currently paused, untouched Train frame.
        """
        facts = self._post("/actor/spec", {})
        if start_frame is not None and ("practice_pool" not in facts or same_start or
                                       any(x is not None for x in (category, garment_index, practice_start))):
            raise ValueError("start_frame requires Train practice and selects the start on its own")
        checkout = nullcontext((None, None))
        if revision is not None:
            if "practice_pool" not in facts:
                raise ValueError("revision trials require a Train practice pool")
            from .revisions import policy_revision
            checkout = policy_revision(self._work_dir(), revision)
        with checkout as (commit, workspace):
            result = self._run_trial(category, garment_index, same_start, module, montage,
                                     timeout if timeout is not None else 60 + 0.4 * facts["action_budget"],
                                     review, practice_start, commit, workspace, "practice_pool" in facts, start_frame)
        session = self._session_info()
        if "practice_pool" in facts or session.get("phase") == "practice":
            from .budget import budget_line, remaining_budget
            result["budget"] = remaining_budget(session, result.get("episodes_left"))
            print(budget_line(result["budget"]), file=sys.stderr, flush=True)
        return result

    @contextmanager
    def _trial_connection(self, frame, workspace, timeout, revision=None, module="work.fold"):
        binding = self._post("/actor/start_trial", {
            "frame": frame, "checkout": workspace.name if workspace else None, "timeout": timeout,
            "revision": revision, "module": module,
        })
        runner = Robot(f"{self.url}/trial/{binding['id']}")
        try:
            yield runner
        finally:
            runner._post("/actor/end_trial", {})

    def _run_trial(self, category, garment_index, same_start, module, montage, timeout,
                   review, practice_start, commit, workspace, train, start_frame):
        obs = self.observe()
        if obs.get("trial_active"):
            raise RuntimeError("a practice trial is already running")
        if start_frame is not None and (obs.get("frame") != start_frame or obs.get("step") != 0):
            raise RuntimeError("the selected Train starting frame has changed; retry the comparison")
        if (obs.get("done") or obs.get("step")
                or same_start or category is not None or garment_index is not None
                or practice_start is not None):
            previous_starts = obs.get("starts_total")
            obs = self.reset(same_start=same_start, category=category, garment_index=garment_index,
                             practice_start=practice_start)
            if commit is not None and not obs.get("done") and (category is not None or garment_index is not None):
                wrong_category = category is not None and category != obs["practice_category"]
                wrong_garment = garment_index is not None and garment_index != obs["practice_garment_index"]
                if wrong_category or wrong_garment or obs["start_index"] < previous_starts:
                    raise RuntimeError("a different Train start was already loading; retry the requested trial")
        result = {key: obs[key] for key in ("episode", "start_index", "garment_id", "placement_id",
                                            "practice_category", "practice_garment_index")
                  if key in obs}
        if obs.get("done"):
            for key in ("episodes_left", "session_seconds_left"):
                if key in obs:
                    result[key] = obs[key]
            return {**result, "reason": obs.get("reason"), "steps": 0, "returncode": None,
                    "error": "the simulator ended the episode before the policy ran"}
        connection = self._trial_connection(obs["frame"], workspace, timeout, commit, module) if train else nullcontext(self)
        with connection as runner:
            return runner._execute_trial(obs, result, module, montage, timeout, review, commit, workspace)

    def _execute_trial(self, obs, result, module, montage, timeout, review, commit, workspace):
        env = dict(os.environ, LAUNDRY_URL=self.url)
        if commit is not None:
            result["revision"] = commit
            env["PYTHONPATH"] = str(workspace)
        if review:
            self._post("/actor/review", {"episode": obs["episode"], "record": True})
        started = time.time()
        try:
            run = subprocess.run([sys.executable, "-m", module], capture_output=True, text=True, errors="replace",
                                 timeout=timeout, env=env, cwd=workspace)
            stdout, stderr = run.stdout, run.stderr
            result["returncode"] = run.returncode
        except subprocess.TimeoutExpired as late:
            def text(value):
                return value.decode(errors="replace") if isinstance(value, bytes) else value or ""
            stdout, stderr = text(late.stdout), text(late.stderr)
            result.update(returncode=None, error=f"{module} did not return within {timeout} s")
        result.update(stdout=stdout[-1500:], stderr=stderr[-1500:])
        if workspace is not None:
            from .logs import save_trial_logs
            try:
                result["log_dir"] = str(save_trial_logs(workspace, obs["episode"], commit, stdout, stderr))
            except OSError as error:
                result["log_error"] = str(error)
        after = self.observe()
        if after.get("episode") != obs.get("episode"):
            raise RuntimeError("episode changed during the trial; result cannot be attributed to this start")
        done = bool(after.get("done"))
        result.update(reason=after.get("reason") if done else "not_finished",
                      steps=after.get("targets_issued") if done else after.get("step"),
                      seconds=round(time.time() - started, 1))
        for key in ("episodes_left", "session_seconds_left"):
            if key in after:
                result[key] = after[key]
        if "fold_checks" in after:
            result["fold_checks"] = after["fold_checks"]
        if review:
            result["review"] = self.review(obs["episode"])
        if montage:
            frames = [entry["image"] for entry in self.trail()]
            if after.get("images"):
                frames.append(after["images"]["top"])
            if frames:
                self.montage(frames, montage)
                result["montage"] = str(montage)
        return result

    def coverage(self, revision="HEAD", candidate=None):
        """Summarize recorded Train attempts for one or two work/ revisions, without resetting."""
        from .coverage import policy_coverage
        if "practice_pool" not in self._post("/actor/spec", {}):
            raise ValueError("coverage is available only in Train practice")
        return policy_coverage(self._work_dir(), self.history(), revision, candidate)

    def compare(self, baseline, candidate, *, category=None, garment_index=None, garments=None,
                pairs=2, fresh=1, timeout=None, review=False):
        """Yield one result per Train episode, tagged baseline, candidate or fresh.

        For each selected Train garment, run both commits on paired placements,
        then just the candidate on fresh ones. Pass a single category and index,
        or garments=[(category, garment_index), ...] in the desired order.
        """
        from .revisions import resolve_policy_revision, revision_control_digest
        facts = self._post("/actor/spec", {})
        pool = facts.get("practice_pool", {})
        if garments is None:
            garments = [(category, garment_index)]
        elif category is not None or garment_index is not None:
            raise ValueError("pass either garments or a single category and garment_index")
        garments = list(garments)
        if not garments:
            raise ValueError("select at least one Train garment")
        for garment in garments:
            if not isinstance(garment, (tuple, list)) or len(garment) != 2:
                raise ValueError("each Train garment must be a (category, garment_index) pair")
            cat, index = garment
            if not isinstance(cat, str) or cat not in pool or type(index) is not int or not 0 <= index < pool[cat]:
                raise ValueError("choose a category and garment_index from the Train practice pool")
        if type(pairs) is not int or pairs < 1 or type(fresh) is not int or fresh < 0:
            raise ValueError("pairs must be a positive integer and fresh a nonnegative integer")
        if facts["max_attempts_per_start"] < 2:
            raise ValueError("matched comparisons need two attempts per Train start")
        work = self._work_dir()
        baseline = resolve_policy_revision(work, baseline)
        candidate = resolve_policy_revision(work, candidate)
        different = revision_control_digest(work, baseline) != revision_control_digest(work, candidate)
        if not different:
            print("Both revisions have identical Python control files. Running the requested repeats.",
                  file=sys.stderr, flush=True)
        obs = self.observe()
        if obs.get("trial_active"):
            raise RuntimeError("a practice trial is already running")
        use_current = (not obs.get("done") and obs["step"] == 0 and obs["start_attempt"] == 0
                       and "practice_demo" not in obs
                       and obs.get("practice_category") == garments[0][0]
                       and obs.get("practice_garment_index") == garments[0][1])
        needed = len(garments) * (2 * pairs + fresh)
        available = obs["episodes_left"] + int(use_current)
        if needed > available:
            raise ValueError(f"comparison needs {needed} episodes; {available} available for the selected garments")
        for n, (category, garment_index) in enumerate(garments):
            frame = obs["frame"] if n == 0 and use_current else None
            for row in self._compare_garment(baseline, candidate, category, garment_index,
                                             pairs, fresh, frame, timeout, review):
                row["control_code_changed"] = different
                yield row
                if row.get("comparison_stopped"):
                    return

    def _compare_garment(self, baseline, candidate, category, garment_index, pairs, fresh, frame, timeout, review):
        garment = dict(category=category, garment_index=garment_index)
        for i in range(pairs + fresh):
            paired = i < pairs
            start = {"start_frame": frame} if i == 0 and frame is not None else garment
            runs = (("baseline", baseline), ("candidate", candidate)) if paired else (("fresh", candidate),)
            for role, revision in runs:
                row = self.trial(revision=revision, timeout=timeout, review=review, **start)
                row["role"] = role
                if row["reason"] == "not_finished" and row["steps"] == 0 and row["returncode"] != 0:
                    row["comparison_stopped"] = "policy failed before submitting an action"
                    yield row
                    return
                if role == "baseline":
                    start = {"practice_start": row["start_index"]}
                yield row

    @staticmethod
    def montage(images, path, columns=4):
        """Tile camera frames at half size into one PNG."""
        import base64
        import numpy as np
        from .png import decode_rgb, write_png
        tiles = [decode_rgb(image)[::2, ::2, :3] for image in images]
        h, w, _ = tiles[0].shape
        rows = -(-len(tiles) // columns)
        sheet = np.zeros((rows * h, min(columns, len(tiles)) * w, 3), dtype=np.uint8)
        for n, tile in enumerate(tiles):
            r, c = divmod(n, columns)
            sheet[r*h:(r+1)*h, c*w:(c+1)*w] = tile[:h, :w]
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        write_png({"base64": base64.b64encode(sheet.tobytes()).decode("ascii"),
                   "dtype": "uint8", "shape": list(sheet.shape)}, path)

    def submit(self, frame, targets):
        """Submit successive bimanual targets and await a new frame or ending."""
        self._post("/actor/submit", {"frame": frame, "targets": targets})
        return self.observe()

    def scene(self):
        """Fixed geometry reported by the simulator: arm bases and the top camera."""
        if self._scene is None:
            from .scene import Scene
            self._scene = Scene(self._post("/actor/spec", {}).get("scene"))
        return self._scene

    def to_world(self, arm, point):
        """World XYZ of a point given in that arm's base frame."""
        return self.scene().to_world(arm, point).tolist()

    def to_base(self, arm, point):
        """That arm's base-frame XYZ of a world point, ready for ik_to."""
        return self.scene().to_base(arm, point).tolist()

    @staticmethod
    def depth(obs):
        """Top-camera depth in metres as a (480, 640) array; 0 means no reading."""
        from .scene import decode_depth
        return decode_depth(obs.get("depth"))

    def locate(self, obs, u, v):
        """World XYZ of what the top camera sees at image column u, row v."""
        import numpy as np
        depth = self.depth(obs)
        u, v = int(round(u)), int(round(v))
        if not (0 <= v < depth.shape[0] and 0 <= u < depth.shape[1]):
            raise ValueError("pixel is outside the image")
        patch = depth[max(v-1, 0):v+2, max(u-1, 0):u+2]
        if not (patch > 0).any():
            raise ValueError("no depth reading at that pixel")
        z = float(np.median(patch[patch > 0]))
        scene = self.scene()
        camera = [(u - scene.cx) * z / scene.fx, (v - scene.cy) * z / scene.fy, z]
        return (scene.camera_rotation @ camera + scene.camera_position).tolist()

    def pixel(self, point):
        """Top-image (column, row) where a world point appears."""
        u, v, _ = self.scene().pixel(point)
        return [float(u), float(v)]

    def cloud(self, obs, stride=4):
        """World points seen by the top camera and their pixels, as two arrays."""
        return self.scene().cloud(self.depth(obs), stride)

    def table_height(self, obs):
        """World z in metres of the largest level surface the top camera sees."""
        import numpy as np
        z = self.cloud(obs, 2)[0][:, 2]
        counts, edges = np.histogram(z, np.arange(z.min(), z.max() + 0.004, 0.002))
        peak = counts.argmax()
        return float(z[(z >= edges[peak] - 0.002) & (z <= edges[peak + 1] + 0.002)].mean())

    def wrist_pixel(self, obs, arm, point):
        """(column, row) of a world point in that arm's wrist image, as posed in this frame."""
        import numpy as np
        from .scene import _rotation
        pose = (obs.get("wrist_cameras") or {}).get(arm)
        k = (self._post("/actor/spec", {}).get("scene") or {}).get(f"{arm}_wrist_camera_intrinsics")
        if not pose or not k:
            raise RuntimeError("this simulator reported no wrist camera calibration")
        x, y, z = _rotation(pose["quat_ros_wxyz"]).T @ (np.asarray(point, dtype=float) - pose["position"])
        if z <= 0:
            raise ValueError("point is behind that wrist camera")
        return [k[0][0] * x / z + k[0][2], k[1][1] * y / z + k[1][2]]

    @staticmethod
    def fk(joints, arm):
        """Modelled gripper position (m), 3x3 orientation, tilt and roll for a 12-angle pose."""
        from .kinematics import STARTS, gripper_pose, gripper_tilt
        position, orientation = gripper_pose(joints, arm)
        return {"position": position.tolist(), "orientation": orientation.tolist(),
                "tilt": gripper_tilt(joints, arm), "roll": joints[STARTS[arm] + 4]}

    @staticmethod
    def ik(obs, arm, delta):
        """Plan a base-frame XYZ displacement in metres without moving."""
        from .kinematics import relative_target
        return relative_target(obs["joints"], arm, delta)

    @staticmethod
    def ik_to(joints, arm, position, tilt=None, roll=None):
        """Plan a 12-angle target placing that gripper at a base-frame XYZ position.

        tilt is the gripper's angle from straight down in radians: 0 points down,
        pi/2 is level pointing away from the base. roll is the wrist roll joint
        angle. Leave either out to let the planner choose it.
        """
        from .kinematics import absolute_target
        return absolute_target(joints, arm, position, tilt, roll)

    @staticmethod
    def joint_path(start, end, steps, ease=True):
        """Rows easing every joint from one 12-angle pose to another."""
        from .kinematics import joint_path
        return joint_path(start, end, steps, ease)

    @staticmethod
    def cartesian_path(joints, goals, steps, ease=True, tilt=None, roll=None, gripper=None):
        """Rows moving grippers in straight lines, e.g. goals={"left": [x, y, z]}.

        tilt, roll and gripper may each be a number (held constant), a (start, end)
        pair interpolated smoothly along the path (with None meaning the starting
        value), or a dict by arm.
        """
        from .kinematics import cartesian_path
        return cartesian_path(joints, goals, steps, ease, tilt, roll, gripper)

    @staticmethod
    def rgb(obs, camera):
        """Decode a camera frame from obs into a (H, W, 3) uint8 numpy array."""
        from .png import decode_rgb
        return decode_rgb(obs["images"][camera])

    @staticmethod
    def photo(obs, camera, path):
        """Write a PNG from this exact observation without advancing physics."""
        from .png import write_png
        write_png(obs["images"][camera], path)
