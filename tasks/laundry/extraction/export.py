"""Reconstruct synchronized 10 Hz observations and 500 Hz future action chunks."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from ..fidelity.eligibility import qualified
from .run import VERSION, checksum, digest, manifest, save
from .worker import pack


def windows(ticks):
    # Row 299 is the last state after the fixed drop. Exclude the automatic final hold.
    start = 299
    for i in range(start, start+ticks, 50):
        yield i, slice(i+1, min(i+51, start+ticks+1))


def live_sample(root, report):
    return root/("candidate" if report.get("candidate") and not report.get("demo") else "demo")/"00.npz"


def verified(root):
    report = json.loads((root/"score.json").read_text())
    if (report.get("split") != "practice" or report.get("benchmark") != VERSION
            or not all(report.get(k) is True for k in ("success", "geometry_ok", "controlled"))
            or not (report.get("candidate") is True or report.get("demo") is True)
            or "error" in report or not live_sample(root, report).is_file()):
        raise ValueError("only successful practice trials can be exported")
    if not qualified(report):
        raise ValueError("no passing independent physics review for this recording")
    path = root/"trajectory.npz"
    index = report["index"]
    if (type(index) is not int or not 0 <= index < 100
            or manifest()["practice"][index] != report["seed"]
            or checksum(path) != report["trajectory_sha256"]
            or digest((root/"policy.py").read_text()) != report["policy_sha256"]):
        raise ValueError("recording, split or policy mismatch")
    with np.load(path, allow_pickle=False) as f:
        for key in ("benchmark", "split", "seed", "index", "policy_sha256"):
            if f[key].item() != report[key]:
                raise ValueError("recording metadata mismatch")
        data = {key:f[key] for key in ("time", "qpos", "qvel", "command", "xyz", "faces", "offsets")}
    n = report["ticks"]+400
    if (report["ticks"] <= 0 or report["frames"] != n or len(data["time"]) != n
            or not np.allclose(data["time"], np.arange(1, n+1)*.002, atol=1e-8, rtol=0.)):
        raise ValueError("invalid trial timing")
    return report, data


def export(root, destination):
    import mujoco as mj
    from ..yam import station
    from ..yam_camera import cameras
    if destination.exists():
        raise FileExistsError(destination)
    report, data = verified(root)
    model = station()
    pose = mj.MjData(model)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        folder = Path(tmp)/"samples"
        folder.mkdir()
        for k, (i, future) in enumerate(windows(report["ticks"])):
            pose.qpos[:] = data["qpos"][i]
            pose.qvel[:] = data["qvel"][i]
            mj.mj_forward(model, pose)
            view = {key:data[key][i] for key in ("time", "qpos", "qvel", "command")}
            view["cameras"] = cameras(model, pose, data["xyz"][i], data["faces"], data["offsets"])
            obs = pack(view)
            if k == 0:
                with np.load(live_sample(root, report)) as live:
                    if not all(np.array_equal(live[key], value) for key, value in obs.items()):
                        raise ValueError("first reconstructed view differs from live observation")
            np.savez_compressed(folder/f"{k:04d}.npz", **obs, future_commands=data["command"][future])
        save(folder/"metadata.json", dict(benchmark=VERSION, observation_hz=10, action_hz=500,
                                           samples=k+1, source_sha256=report["trajectory_sha256"]))
        folder.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.trial, args.destination)
