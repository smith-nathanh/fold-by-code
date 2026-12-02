"""Replay recorded demonstrations through the bridge, with no model in the loop.

Each demonstration's garment is placed where it was recorded and its joint
commands are sent as they were recorded, one row per simulation step. If the
scorer reports folds, this simulator setup grasps cloth as the recording one did.

The demonstrations file is JSON: {"garment", "kind", "episodes": [{"index",
"pose": [x, y, z, roll, pitch, yaw], "actions": [[12 joint targets], ...]}]}.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
from threading import Thread

from .bridge import MAX_CHUNK, Session, server_for
from .client import Robot

# The scorer looks every 30 steps. Holding the last command this long after a
# demonstration ends gives it two more looks at the finished fold.
HOLD = 60


def replay(robot, demos, log):
    """Send each demonstration and report how its episode ended."""
    results = []
    obs = robot.observe()
    for number, demo in enumerate(demos):
        if number:
            obs = robot.reset()
        if obs.get("done"):
            raise RuntimeError(f"episode {number} did not start: {obs.get('reason')}")
        start = [round(value, 3) for value in obs["joints"]]
        rows = demo["actions"] + [demo["actions"][-1]] * HOLD
        for first in range(0, len(rows), MAX_CHUNK):
            obs = robot.submit(obs["frame"], rows[first:first + MAX_CHUNK])
            if obs.get("done"):
                break
        results.append({"demonstration": demo["index"], "frames": len(demo["actions"]),
                        "ended": obs.get("reason") if obs.get("done") else "still_running",
                        "steps": obs.get("targets_issued", obs.get("step")),
                        "start_joints": start})
    placed = [event["garment_info"]["object_initial_pose"]["Garment"] for event in
              map(json.loads, Path(log).read_text().splitlines())
              if event["event"] == "reset" and event.get("garment_info")]
    for result, demo, pose in zip(results, demos, placed):
        result["pose_error"] = max(abs(a - b) for a, b in zip(pose, demo["pose"]))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demos", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.demos.read_text())
    demos = data["episodes"]
    output = args.output.resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    budget = max(len(demo["actions"]) for demo in demos) + HOLD
    with (output / "episode.jsonl").open("x") as log, (output / "sim.log").open("x") as sim_log:
        session = Session(data["garment"], data["kind"], 0, budget, log, episodes=len(demos),
                          frames=output / "frames", poses=[demo["pose"] for demo in demos])
        with server_for(session, 0) as server:
            env = dict(os.environ, LAUNDRY_SIM_URL=server.simulator_url)
            sim = subprocess.Popen(["bash", "scripts/run-agent-sim.sh"], env=env,
                                   stdout=sim_log, stderr=subprocess.STDOUT)

            def watch_sim():
                sim.wait()
                with session.changed:
                    session.finish("simulator_exited")

            listener = Thread(target=server.serve_forever)
            watcher = Thread(target=watch_sim)
            listener.start()
            watcher.start()
            try:
                results = replay(Robot(f"http://127.0.0.1:{server.server_port}"), demos,
                                 output / "episode.jsonl")
                with session.changed:
                    session.finish("replay_complete")
            finally:
                if sim.poll() is None:
                    try:
                        sim.wait(timeout=90)
                    except subprocess.TimeoutExpired:
                        sim.kill()
                watcher.join()
                server.shutdown()
                listener.join()
    folds = sum(result["ended"] == "success" for result in results)
    summary = {"garment": data["garment"], "folds": folds, "replayed": len(results),
               "episodes": results}
    (output / "replay.json").write_text(json.dumps(summary, indent=1))
    for result in results:
        print("Demonstration", result["demonstration"], "ended", result["ended"], "at step",
              result["steps"], "pose error", round(result["pose_error"], 4), flush=True)
    print(f"Replay result: {folds} of {len(results)} demonstrations folded", flush=True)


if __name__ == "__main__":
    main()
