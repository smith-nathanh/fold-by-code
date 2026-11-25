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


def measure_lift(robot, output):
    import numpy as np

    obs = robot.observe()
    obs = robot.submit(obs["frame"], [obs["joints"]] * 20)
    start = obs["step"]
    target = obs["joints"].copy()
    for arm, first in (("left", 0), ("right", 6)):
        target[first:first+6] = robot.ik(obs, arm, [0, 0, .01])[first:first+6]
    after = robot.submit(obs["frame"], [target] * 32)
    trace = list(map(json.loads, (output / "positions.jsonl").read_text().splitlines()))
    shifts = {arm: (1000 * (np.array(trace[after["step"]][arm]) - trace[start][arm])).tolist()
              for arm in ("left", "right")}
    print("Isaac measured displacement XYZ (mm):", shifts, flush=True)
    (output / "lift.json").write_text(json.dumps(shifts))
    robot.submit(after["frame"], [target])
    if any(np.linalg.norm(np.asarray(shift) - [0, 0, 10]) > 3 for shift in shifts.values()):
        raise RuntimeError("Lift exceeded 3 mm displacement error")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lift", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    with (output / "episode.jsonl").open("x") as log, (output / "sim.log").open("x") as sim_log:
        episode = Episode("Top_Long_Seen_0", "top_long", 0, 53 if args.lift else BUDGET, log)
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
