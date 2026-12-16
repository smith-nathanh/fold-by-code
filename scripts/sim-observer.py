"""Run upstream evaluation, adding overhead depth, the fixed scene calibration,
joint motor torque and wrist camera poses to what the simulator sends the bridge. With LAUNDRY_LIFT_TRACE set, also record
simulation-measured gripper positions for the planner check."""
import base64
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, os.getcwd())
from scripts import eval as evaluator


def launch_with_observer(args):
    from isaaclab.app import AppLauncher
    # Upstream launch_app_from_args overwrites args.kit_args, discarding any
    # CLI --kit_args. Preserve upstream's log settings and force hangDetector
    # off (our main loop pauses by design while the actor thinks).
    extra = (getattr(args, "kit_args", "") or "").strip()
    base = (
        "--/log/level=error --/log/fileLogLevel=error --/log/outputStreamLevel=error "
        "--/app/hangDetector/enabled=false"
    )
    args.kit_args = f"{base} {extra}".strip() if extra and "--/app/hangDetector/enabled=false" not in extra else base
    app = AppLauncher(vars(args)).app
    import carb.settings
    hd = carb.settings.get_settings().get("/app/hangDetector/enabled")
    if hd is not False:
        raise RuntimeError(f"Expected /app/hangDetector/enabled=False, got {hd!r}")
    from scripts.eval_policy.remote_policy import RemotePolicy
    from isaaclab.utils.math import quat_apply, quat_mul
    import numpy as np
    import torch

    serialize = RemotePolicy.serialize_observation
    trace = os.environ.get("LAUNDRY_LIFT_TRACE")
    scene = {}

    def describe(env):
        """Read the parts of the scene that stay fixed during an episode."""
        facts, unavailable = {}, {}

        def record(name, read):
            try:
                facts[name] = read()
            except Exception as error:  # A missing attribute must not stop the run.
                unavailable[name] = repr(error)

        def limits(arm):
            for name in ("joint_pos_limits", "joint_limits", "soft_joint_pos_limits"):
                if hasattr(arm.data, name):
                    return getattr(arm.data, name)[0].tolist()
            raise AttributeError("no joint limit attribute")

        def base_quat(arm):
            # The USD articulation root is yawed a quarter turn from the URDF
            # base_link frame the kinematics use. Compose root * Rz(-90 deg).
            w, x, y, z = arm.data.root_quat_w[0].tolist()
            c, s = 0.5 ** 0.5, -(0.5 ** 0.5)
            return [w*c - z*s, x*c + y*s, y*c - x*s, w*s + z*c]

        def base_position(arm):
            # The URDF base_link origin sits at a fixed offset from the USD root.
            # Measured in Isaac on 2026-11-29: the same to 0.4 mm for both arms and
            # for the gripper link and gripper frame, across the planner check's poses.
            w, x, y, z = base_quat(arm)
            rotation = np.array([[1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
                                 [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
                                 [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]])
            root = np.array(arm.data.root_pos_w[0].tolist())
            return (root + rotation @ [-0.01576, 0.02072, 0.03247]).tolist()

        for side in ("left", "right"):
            arm = getattr(env, side + "_arm")
            record(side + "_base_position", lambda: base_position(arm))
            record(side + "_root_position", lambda: arm.data.root_pos_w[0].tolist())
            record(side + "_base_quat_wxyz", lambda: base_quat(arm))
            record(side + "_root_quat_wxyz", lambda: arm.data.root_quat_w[0].tolist())
            record(side + "_joint_names", lambda: list(arm.joint_names))
            record(side + "_joint_limits", lambda: limits(arm))
        camera = env.top_camera
        record("top_camera_position", lambda: camera.data.pos_w[0].tolist())
        record("top_camera_quat_ros_wxyz", lambda: camera.data.quat_w_ros[0].tolist())
        record("top_camera_intrinsics", lambda: camera.data.intrinsic_matrices[0].tolist())
        for side in ("left", "right"):
            wrist = getattr(env, side + "_camera")
            record(side + "_wrist_camera_intrinsics",
                   lambda: wrist.data.intrinsic_matrices[0].tolist())
        if unavailable:
            facts["unavailable"] = unavailable
        return facts

    def wrist_pose(env, side):
        # The camera sensor's own pose reading does not follow the arm (measured
        # 34 cm off on 2026-11-29), so place the camera from the gripper link it
        # is mounted on and the mounting offset in the environment's settings.
        arm = getattr(env, side + "_arm")
        i = arm.body_names.index("gripper")
        link_pos = arm.data.body_link_pos_w[:, i]
        link_quat = arm.data.body_link_quat_w[:, i]
        offset = getattr(env.cfg, side + "_wrist").offset
        if offset.convention != "ros":
            raise ValueError("wrist camera offset is not in the ROS convention")
        pos = torch.tensor([offset.pos], device=link_pos.device, dtype=link_pos.dtype)
        rot = torch.tensor([offset.rot], device=link_pos.device, dtype=link_pos.dtype)
        return {"position": (link_pos + quat_apply(link_quat, pos))[0].tolist(),
                "quat_ros_wxyz": quat_mul(link_quat, rot)[0].tolist()}

    start_state = {}
    post = RemotePolicy.post

    def _get_rng_state(rng):
        if hasattr(rng, "get_state"):
            return ("legacy", rng.get_state())
        if hasattr(rng, "bit_generator"):
            return ("generator", rng.bit_generator.state)
        return None

    def _set_rng_state(rng, saved):
        if saved is None:
            return
        kind, state = saved
        if kind == "legacy" and hasattr(rng, "set_state"):
            rng.set_state(state)
        elif kind == "generator" and hasattr(rng, "bit_generator"):
            rng.bit_generator.state = state

    def _reseed_garment_rng(env, garment_name, seed):
        """Deterministically seed env.garment_rng for a (garment, seed) pair."""
        import hashlib
        digest = hashlib.sha256(f"{garment_name}:{seed}".encode()).hexdigest()[:8]
        seed_int = int(digest, 16)
        rng = env.garment_rng
        if hasattr(rng, "seed"):
            rng.seed(seed_int)
        else:
            env.garment_rng = np.random.default_rng(seed_int)

    def _apply_task_rng(env, task):
        if "rng" not in start_state:
            start_state["rng"] = _get_rng_state(env.garment_rng)
        if task.get("initial_pose") is not None:
            _set_rng_state(env.garment_rng, start_state["rng"])
        elif task.get("reseed_garment_rng") and task.get("seed") is not None:
            _reseed_garment_rng(env, task.get("garment_name", ""), task["seed"])
        else:
            _set_rng_state(env.garment_rng, start_state["rng"])

    def post_with_same_start(policy, endpoint, data):
        """Control the garment layout for each episode.

        By default, rewinds LeHome's garment RNG so repeated episodes on the
        same seed share an identical layout. When the bridge sets
        ``reseed_garment_rng`` (for varied seeded starts without explicit poses),
        deterministically reseeds the RNG from (garment_name, seed) so distinct
        seeds span the full workspace while ``same_start=True`` repeats exactly.
        Applied both on /next_task and right before env.reset() so in-place
        env.switch_garment() calls never clobber the requested seed.
        """
        if "garments" in start_state:
            if endpoint == "/reset":
                # Upstream sends this after settling. The requested pose alone
                # cannot tell us if the garment stayed on the table.
                data = dict(data, placement_error=start_state["garments"].placement_error())
                if start_state["applied"] is not None:
                    data["train_variant"] = start_state["applied"]
            elif endpoint == "/update_check_status":
                # Early success skips the next /infer, including its joint check.
                data = {**data, "observation.state": policy._env.obs_buf["observation.state"].tolist()}
        reply = post(policy, endpoint, data)
        env = getattr(policy, "_env", None)
        if endpoint == "/next_task" and env is not None and not reply.get("shutdown"):
            if start_state.get("hooked_env") is not env:
                start_state["hooked_env"] = env
                place_garment_on_reset(env)
            start_state["task"] = dict(reply)
            start_state["pose"] = reply.get("initial_pose")
            start_state["applied"] = None
            _apply_task_rng(env, start_state["task"])
            if reply.get("check_placement") and "garments" not in start_state:
                # The simulator's Python runs in its own upstream checkout.
                sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
                from foldkit.train_garment import TrainGarments
                start_state["garments"] = TrainGarments(env)
            if "garments" in start_state:
                start_state["garments"].select(reply)
        return reply

    def place_garment_on_reset(env):
        """Apply seeded RNG / explicit pose right around env.reset().

        Running _apply_task_rng here (after remote_loop's env.switch_garment)
        guarantees deterministic per-(garment, seed) layouts even when garments
        are switched in place mid-session.
        """
        reset = env.reset

        def reset_and_place(*args, **kwargs):
            if start_state.get("task") is not None:
                _apply_task_rng(env, start_state["task"])
            result = reset(*args, **kwargs)
            if "garments" in start_state:
                start_state["applied"] = start_state["garments"].place()
            if start_state.get("pose") is not None:
                env.set_all_pose({"Garment": list(start_state["pose"])})
            return result

        env.reset = reset_and_place

    RemotePolicy.post = post_with_same_start

    def observe(policy, obs):
        payload = serialize(policy, obs)
        env = policy._env
        try:
            if not scene:
                scene.update(describe(env))
            payload["scene"] = scene
            depth = obs.get("observation.top_depth")
            if depth is not None:
                array = np.ascontiguousarray(depth)
                payload["top_depth"] = {
                    "base64": base64.b64encode(array.tobytes()).decode("ascii"),
                    "shape": list(array.shape), "dtype": str(array.dtype)}
        except Exception as error:
            payload["observer_error"] = repr(error)
        try:
            # Motor torque per joint, left arm then right, as a real servo reports load.
            payload["joint_effort"] = [value for side in ("left", "right")
                                       for value in getattr(env, side + "_arm").data.applied_torque[0].tolist()]
        except Exception as error:
            payload["observer_error"] = "joint effort: " + repr(error)
        try:
            # Wrist cameras move with the arms, so their pose goes with each frame.
            payload["wrist_cameras"] = {side: wrist_pose(env, side) for side in ("left", "right")}
        except Exception as error:
            payload["observer_error"] = "wrist cameras: " + repr(error)
        if trace:
            state = {}
            for side in ("left", "right"):
                arm = getattr(env, side + "_arm")
                i = arm.body_names.index("gripper")
                pos = arm.data.body_link_pos_w[:, i]
                quat = arm.data.body_link_quat_w[:, i]
                offset = torch.tensor([[-.0079, -.000218121, -.0981274]], device=pos.device)
                state[side] = (pos + quat_apply(quat, offset))[0].tolist()
                state[side + "_link"] = pos[0].tolist()
            with Path(trace).open("a") as f:
                f.write(json.dumps(state) + "\n")
        return payload

    RemotePolicy.serialize_observation = observe
    return app


evaluator.launch_app_from_args = launch_with_observer
evaluator.main()
