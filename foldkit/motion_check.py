"""Run one scripted wrist-motion check on a prepared LeHome host."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from threading import Thread

from .bridge import Session, server_for
from .client import Robot

BUDGET = 12
# Lift check: settle, then three planned 1 cm moves in the arm base frame.
SETTLE, CHUNK = 20, 32
MOVES = (("up", (0, 0, .01)), ("x", (.01, 0, 0)), ("y", (0, .01, 0)))
LIFT_BUDGET = SETTLE + CHUNK * len(MOVES) + 1


def measure(robot, output):
    obs = robot.observe()
    if obs.get("done"):
        raise RuntimeError(f"Episode ended before the first observation: {obs}")
    rest = list(obs["joints"])
    wrist = 4  # Left wrist roll, radians.
    target = rest.copy()
    with (output / "measurements.jsonl").open("x") as trace:
        while not obs.get("done"):
            step = obs["step"]
            for view in ("left", "right", "top"):
                robot.photo(obs, view, output / f"{step:02d}-{view}.png")
            # First hold the measured pose. Then request the same small offset
            # on successive steps so the actuator has time to reach its target.
            target[wrist] = rest[wrist] + (0.12 if step >= 2 else 0.0)
            trace.write(json.dumps(dict(step=step, measured=obs["joints"],
                                        next_target=target)) + "\n")
            trace.flush()
            obs = robot.submit(obs["frame"], [target])
    if obs["reason"] != "budget" or obs["targets_issued"] != BUDGET:
        raise RuntimeError(f"Incomplete motion check: {obs}")


def lift_problems(shifts):
    """Describe where measured millimetre displacements disagree with the 1 cm plans."""
    import numpy as np

    problems = []
    for arm in ("left", "right"):
        moved = shifts[arm]
        up, x, y = (np.asarray(moved[name], dtype=float) for name, _ in MOVES)
        if np.linalg.norm(up - [0, 0, 10]) > 3:
            problems.append(f"{arm} lift is more than 3 mm from 10 mm straight up")
        for name, shift in (("x", x), ("y", y)):
            if abs(np.linalg.norm(shift) - 10) > 3 or abs(shift[2]) > 3:
                problems.append(f"{arm} {name} move is not a level 10 mm displacement")
        # The simulator reports world positions and the arm's heading in the world
        # is not assumed, so the two level moves are compared with each other.
        turn = np.cross(x, y)[2] / (np.linalg.norm(x) * np.linalg.norm(y) or 1)
        if turn < 0.9:
            problems.append(f"{arm} y move is not a left turn of 90 degrees from its x move")
    return problems


def dominant_plane(points, tolerance=0.01, tries=300):
    """Unit normal, offset and share of points for the largest flat surface."""
    import numpy as np

    rng = np.random.default_rng(0)
    best = (None, 0.0, -1)
    for _ in range(tries):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-9:
            continue
        normal /= length
        count = int((np.abs((points - a) @ normal) < tolerance).sum())
        if count > best[2]:
            best = (normal, float(a @ normal), count)
    return best[0], best[1], best[2] / len(points)


def scene_problems(robot, obs, measured, shifts):
    """Check what the actor is told about the scene against the simulator.

    measured holds the simulator's own world positions at this observation: each
    gripper frame and each gripper link origin. shifts holds the measured 1 cm
    moves. Returns the problems found and the figures behind them.
    """
    import numpy as np
    from .kinematics import ARM_JOINTS, ARM_LIMITS, gripper_link_origin

    figures, problems = {}, []
    facts = robot.spec().get("scene") or {}
    if facts.get("unavailable"):
        figures["unavailable"] = facts["unavailable"]
    try:
        scene = robot.scene()
    except RuntimeError as error:
        return [str(error)], figures
    have_depth = True
    try:
        depth = robot.depth(obs)
    except RuntimeError as error:
        problems.append(str(error))
        have_depth = False
    for arm in ("left", "right"):
        # The link origin does not depend on how the link's axes are drawn, so it
        # is the firm test of base pose plus arm model. The gripper frame adds an
        # assumed offset on the simulator side and is reported for information.
        link = np.array(measured[arm + "_link"])
        modelled = scene.to_world(arm, gripper_link_origin(obs["joints"], arm))
        error = 1000 * float(np.linalg.norm(modelled - link))
        figures[f"{arm}_link_model_error_mm"] = error
        figures[f"{arm}_frame_model_error_mm"] = 1000 * float(np.linalg.norm(
            scene.to_world(arm, obs["grippers"][arm]) - measured[arm]))
        if error > 10:
            # One run should say which quarter turn of the base would have fitted.
            position, rotation = scene.base[arm]
            turns = {}
            for quarter in range(4):
                c, s = np.cos(quarter * np.pi / 2), np.sin(quarter * np.pi / 2)
                turned = rotation @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
                turns[quarter * 90] = 1000 * float(np.linalg.norm(
                    position + turned @ gripper_link_origin(obs["joints"], arm) - link))
            figures[f"{arm}_error_mm_by_extra_base_yaw_deg"] = turns
            problems.append(f"{arm} gripper link is modelled {error:.1f} mm from where Isaac has it")
        # The measured direction of the planned +x move gives the base heading directly.
        moved = np.array(shifts[arm]["x"])
        told = scene.base[arm][1][:, 0]
        heading = float(np.degrees(np.arctan2(told[0]*moved[1] - told[1]*moved[0], told[:2] @ moved[:2])))
        figures[f"{arm}_base_heading_error_deg"] = heading
        if abs(heading) > 10:
            problems.append(f"{arm} base heading is off by {heading:.0f} degrees")
        names = facts.get(f"{arm}_joint_names")
        if names != ARM_JOINTS + ["gripper"]:
            problems.append(f"{arm} joint order is {names}")
        limits = facts.get(f"{arm}_joint_limits")
        if limits:
            figures[f"{arm}_joint_limits_rad"] = limits
            loose = [name for name, (low, high), (sim_low, sim_high) in zip(ARM_JOINTS, ARM_LIMITS, limits)
                     if low < sim_low - 0.02 or high > sim_high + 0.02]
            if loose:
                problems.append(f"{arm} planner limits exceed Isaac's for {loose}")
        if have_depth:
            # Camera registration: the arm must appear where the camera model says,
            # and depth there must lead back to the arm. The visible surface is the
            # top of the gripper, so a few centimetres of difference is expected.
            u, v, _ = scene.pixel(link)
            figures[f"{arm}_link_pixel"] = [float(u), float(v)]
            if not (0 <= u < depth.shape[1] and 0 <= v < depth.shape[0]):
                problems.append(f"{arm} gripper projects outside the overhead image at ({u:.0f}, {v:.0f})")
                continue
            try:
                gap = 1000 * float(np.linalg.norm(np.array(robot.locate(obs, u, v)) - link))
            except ValueError as error:
                problems.append(f"{arm} gripper pixel: {error}")
                continue
            figures[f"{arm}_link_depth_gap_mm"] = gap
            if gap > 100:
                problems.append(f"depth at the {arm} gripper's pixel is {gap:.0f} mm from the gripper")
    if not have_depth:
        return problems, figures
    points, _ = scene.cloud(depth, stride=8)
    figures["depth_readings"] = len(points)
    if len(points) < 1000:
        return problems + ["the depth image has too few readings"], figures
    normal, offset, share = dominant_plane(points)
    tilt = float(np.degrees(np.arccos(min(1.0, abs(normal[2])))))
    figures.update(surface_tilt_deg=tilt, surface_share=share,
                   surface_height_m=float(offset / normal[2]) if abs(normal[2]) > 0.5 else None)
    # The largest surface in view is the table or the floor. Both are level, so a
    # tilted result means the camera pose or the depth reading is being misused.
    if tilt > 3:
        problems.append(f"the largest surface seen in depth tilts {tilt:.1f} degrees from level")
    return problems, figures


def extras_problems(robot, obs, measured):
    """Check motor load, wrist camera poses, gripper tilt and table height readings."""
    import numpy as np
    from .kinematics import gripper_link_origin

    figures, problems = {}, []
    scene = robot.scene()
    effort = obs.get("effort")
    if not (isinstance(effort, list) and len(effort) == 12 and np.isfinite(effort).all()):
        problems.append(f"joint effort is not 12 finite numbers: {effort}")
    else:
        figures["effort_nm"] = effort
    for arm in ("left", "right"):
        link, frame = np.array(measured[arm + "_link"]), np.array(measured[arm])
        # Gripper tilt: the model's forward direction against the simulator's.
        told = scene.to_world(arm, obs["grippers"][arm]) - scene.to_world(
            arm, gripper_link_origin(obs["joints"], arm))
        seen = frame - link
        angle = float(np.degrees(np.arccos(np.clip(
            told @ seen / (np.linalg.norm(told) * np.linalg.norm(seen)), -1, 1))))
        figures[f"{arm}_forward_axis_error_deg"] = angle
        if angle > 2:
            problems.append(f"{arm} gripper points {angle:.1f} degrees from where the model has it")
        pose = (obs.get("wrist_cameras") or {}).get(arm)
        try:
            gap = float(np.linalg.norm(np.array(pose["position"]) - link))
            # The table point under the gripper, which a wrist camera may or may
            # not have in view; where it lands is recorded, not judged.
            below = [frame[0], frame[1], robot.table_height(obs)]
            try:
                figures[f"{arm}_table_below_gripper_in_wrist_image"] = [
                    float(x) for x in robot.wrist_pixel(obs, arm, below)]
            except ValueError as error:
                figures[f"{arm}_table_below_gripper_in_wrist_image"] = str(error)
        except (RuntimeError, TypeError, KeyError) as error:
            problems.append(f"{arm} wrist camera: {error}")
            continue
        figures[f"{arm}_wrist_camera_to_gripper_m"] = gap
        # The camera is mounted about 11 cm from the gripper link's origin.
        if not 0.08 <= gap <= 0.14:
            problems.append(f"{arm} wrist camera is reported {gap:.2f} m from its gripper")
    try:
        figures["table_height_m"] = robot.table_height(obs)
    except (RuntimeError, ValueError) as error:
        problems.append(f"table height: {error}")
    return problems, figures


def reset_problems(robot, first, log):
    """Start a second episode and compare its start with the first one's."""
    import numpy as np

    figures, problems = {}, []
    obs = robot.reset()
    if obs.get("done") or obs.get("episode") != 1 or obs.get("step") != 0:
        return [f"reset did not start a second episode: { {k: obs.get(k) for k in ('done', 'reason', 'episode', 'step')} }"], figures
    drift = float(np.abs(np.subtract(obs["joints"], first["joints"])).max())
    figures["reset_joint_difference_rad"] = drift
    if drift > 0.05:
        problems.append(f"arms restart {drift:.2f} rad from where the first episode began")
    poses = [event["garment_info"]["object_initial_pose"] for event in
             map(json.loads, Path(log).read_text().splitlines())
             if event["event"] == "reset" and event.get("garment_info")]
    figures["garment_start_poses"] = poses
    if len(poses) != 2 or poses[0].keys() != poses[1].keys() or any(
            np.abs(np.subtract(poses[0][k], poses[1][k])).max() > 1e-3 for k in poses[0]):
        problems.append("the garment's start pose differs between the two episodes")
    try:
        before, after = robot.depth(first), robot.depth(obs)
        both = (before > 0) & (after > 0)
        figures["reset_depth_changed_share"] = float((np.abs(before - after)[both] > 0.02).mean())
    except RuntimeError:
        pass  # Missing depth is reported by the scene check.
    return problems, figures


def measure_lift(robot, output):
    first = obs = robot.observe()
    obs = robot.submit(obs["frame"], [obs["joints"]] * SETTLE)
    settled = obs
    steps = [obs["step"]]
    for _, delta in MOVES:
        target = obs["joints"].copy()
        for arm, start in (("left", 0), ("right", 6)):
            target[start:start+6] = robot.ik(obs, arm, delta)[start:start+6]
        obs = robot.submit(obs["frame"], [target] * CHUNK)
        steps.append(obs["step"])
    trace = list(map(json.loads, (output / "positions.jsonl").read_text().splitlines()))
    shifts = {arm: {name: [1000 * (after - before) for before, after in
                           zip(trace[steps[i]][arm], trace[steps[i+1]][arm])]
                    for i, (name, _) in enumerate(MOVES)}
              for arm in ("left", "right")}
    print("Isaac measured displacement XYZ (mm):", shifts, flush=True)
    scene_issues, figures = scene_problems(robot, settled, trace[steps[0]], shifts)
    extra_issues, extra = extras_problems(robot, settled, trace[steps[0]])
    figures.update(extra)
    print("Scene check:", figures, flush=True)
    end = robot.submit(obs["frame"], [target])
    reset_issues, reset = reset_problems(robot, first, output / "episode.jsonl")
    if end.get("reason") != "budget":
        reset_issues.append(f"the first episode ended with {end.get('reason')}, not its budget")
    print("Reset check:", {k: v for k, v in reset.items()}, flush=True)
    (output / "lift.json").write_text(json.dumps({**shifts, "scene": figures, "reset": reset}))
    problems = lift_problems(shifts) + scene_issues + extra_issues + reset_issues
    if problems:
        raise RuntimeError("Planner check failed: " + "; ".join(problems))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lift", action="store_true")
    parser.add_argument("--garment", default="Top_Long_Seen_0")
    parser.add_argument("--kind", default="top_long")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    with (output / "episode.jsonl").open("x") as log, (output / "sim.log").open("x") as sim_log:
        episode = Session(args.garment, args.kind, 0, LIFT_BUDGET if args.lift else BUDGET,
                          log, episodes=2 if args.lift else 1, expose_effort=True)
        with server_for(episode, 0) as server:
            url = f"http://127.0.0.1:{server.server_port}"
            env = dict(os.environ, LAUNDRY_SIM_URL=server.simulator_url)
            if args.lift:
                env["LAUNDRY_LIFT_TRACE"] = str(output / "positions.jsonl")
            sim = subprocess.Popen(["bash", "scripts/run-agent-sim.sh"], env=env,
                                   stdout=sim_log, stderr=subprocess.STDOUT)

            def watch_sim():
                sim.wait()
                with episode.changed:
                    episode.finish("simulator_exited")

            listener = Thread(target=server.serve_forever)
            watcher = Thread(target=watch_sim)
            listener.start()
            watcher.start()
            try:
                if args.lift:
                    measure_lift(Robot(url), output)
                else:
                    measure(Robot(url), output)
                with episode.changed:
                    episode.finish("check_complete")
                if sim.wait(timeout=90):
                    raise RuntimeError(f"Simulator failed. Inspect {sim_log.name}")
            finally:
                if sim.poll() is None:
                    sim.terminate()
                    try:
                        sim.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        sim.kill()
                watcher.join()
                server.shutdown()
                listener.join()
    print(f"Motion sequence complete. Inspect joint response and camera frames in {output}.")


if __name__ == "__main__":
    main()
