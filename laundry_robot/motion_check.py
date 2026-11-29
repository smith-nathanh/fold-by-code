"""Run one scripted wrist-motion check on a prepared LeHome host."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from threading import Thread

from .bridge import Episode, server_for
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


def scene_problems(robot, obs, measured):
    """Check what the actor is told about the scene against the simulator.

    measured holds the simulator's own world position of each gripper frame at
    this observation. Returns the problems found and the figures behind them.
    """
    import numpy as np
    from .kinematics import ARM_JOINTS, ARM_LIMITS

    figures, problems = {}, []
    facts = robot.spec().get("scene") or {}
    if facts.get("unavailable"):
        figures["unavailable"] = facts["unavailable"]
    try:
        robot.scene()
    except RuntimeError as error:
        return [str(error)], figures
    for arm in ("left", "right"):
        modelled = np.array(robot.to_world(arm, obs["grippers"][arm]))
        error = 1000 * float(np.linalg.norm(modelled - measured[arm]))
        figures[f"{arm}_gripper_model_error_mm"] = error
        if error > 10:
            problems.append(f"{arm} gripper is modelled {error:.1f} mm from where Isaac has it")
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
    try:
        points, _ = robot.cloud(obs, stride=8)
    except RuntimeError as error:
        return problems + [str(error)], figures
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


def measure_lift(robot, output):
    obs = robot.observe()
    obs = robot.submit(obs["frame"], [obs["joints"]] * SETTLE)
    settled = obs
    steps = [obs["step"]]
    for _, delta in MOVES:
        target = obs["joints"].copy()
        for arm, first in (("left", 0), ("right", 6)):
            target[first:first+6] = robot.ik(obs, arm, delta)[first:first+6]
        obs = robot.submit(obs["frame"], [target] * CHUNK)
        steps.append(obs["step"])
    trace = list(map(json.loads, (output / "positions.jsonl").read_text().splitlines()))
    shifts = {arm: {name: [1000 * (after - before) for before, after in
                           zip(trace[steps[i]][arm], trace[steps[i+1]][arm])]
                    for i, (name, _) in enumerate(MOVES)}
              for arm in ("left", "right")}
    print("Isaac measured displacement XYZ (mm):", shifts, flush=True)
    scene_issues, figures = scene_problems(robot, settled, trace[steps[0]])
    print("Scene check:", figures, flush=True)
    (output / "lift.json").write_text(json.dumps({**shifts, "scene": figures}))
    robot.submit(obs["frame"], [target])
    problems = lift_problems(shifts) + scene_issues
    if problems:
        raise RuntimeError("Planner check failed: " + "; ".join(problems))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lift", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    with (output / "episode.jsonl").open("x") as log, (output / "sim.log").open("x") as sim_log:
        episode = Episode("Top_Long_Seen_0", "top_long", 0, LIFT_BUDGET if args.lift else BUDGET, log)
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
