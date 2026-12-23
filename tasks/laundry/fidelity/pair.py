"""Verify a recorded/replanned practice 000 pair and localize any lower-shirt lift."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from ..extraction.run import VERSION, checksum, save
from ..yam import station
from ..yam_camera import cameras
from .review import compare
from .station import replan


def lower_motion(data):
    """First 10 mm rise of any lower vertex from its own pre-lift height."""
    hz = int(data["physics_hz"])
    begin = round(3.7*hz)-1
    n = int(data["offsets"][1])
    z = data["xyz"][begin:, :n, 2].astype(float)
    t = data["time"][begin:]
    def first(mask):
        i = np.flatnonzero(mask)
        return round(float(t[i[0]]), 6) if len(i) else None

    peak = z.max(axis=1)
    return dict(first_10mm_rise_s=first((z-z[0]).max(axis=1) >= .01),
                first_at_rim_s=first(peak >= .12),
                peak_s=round(float(t[peak.argmax()]), 6),
                peak_mm=float(1000*peak.max()),
                min_rim_margin_mm=float(1000*(.12-peak.max())),
                max_vertices_at_rim=int((z >= .12).sum(axis=1).max()))


def from_capture(data, settled):
    idx = round(.6*int(data["physics_hz"]))-1
    model = station()
    state = mj.MjData(model)
    state.qpos[:] = data["qpos"][idx]
    state.qvel[:] = data["qvel"][idx]
    mj.mj_forward(model, state)
    view = cameras(model, state, data["xyz"][idx], data["faces"], data["offsets"])
    return replan(dict(cameras=view, command=data["command"][idx]), settled)


def verify(source, root):
    with np.load(source) as f:
        ref = dict(f)
    if (str(ref["benchmark"]) != VERSION or str(ref["split"]) != "practice"
            or int(ref["seed"]) != 1001 or len(ref["time"]) != 5400):
        raise ValueError("expected v1 practice 000")
    sha = checksum(source)
    report = dict(source_sha256=sha)
    for name in ("recorded", "replanned"):
        folder = root/name
        path = folder/"replay.npz"
        row = json.loads((folder/"audit.json").read_text())
        with np.load(path) as f:
            data = dict(f)
        metadata = {key:data[key].item() for key in
                    ("backend", "physics_hz", "iterations", "epsilon", "seed")}
        if (row["source_sha256"] != sha or row["replay_sha256"] != checksum(path)
                or row["replanned"] != (name == "replanned")
                or any(row[k] != v for k, v in metadata.items())
                or metadata["physics_hz"] != 2000 or metadata["backend"] != "nedo-layers"):
            raise ValueError("inconsistent replay metadata")
        if name == "recorded":
            compare(ref, data)
            report.update(metadata)
            prefix = {k:data[k][:1200].copy() for k in ("qpos", "qvel", "xyz", "command")}
            commands, plan = from_capture(data, ref["command"][:300])
        else:
            if any(report[k] != v for k, v in metadata.items()):
                raise ValueError("different physics")
            for k, v in prefix.items():
                np.testing.assert_array_equal(data[k][:1200], v)
            compare({**ref, "command":commands}, data)
            stored = json.loads((folder/"plan.json").read_text())
            changed = int(np.any(abs(commands-ref["command"]) > 1.e-10, axis=(1, 2)).sum())
            if stored["different_ticks"] != changed or stored["plan"] != [list(p) for p in plan]:
                raise ValueError("plan differs from reconstructed observation")
            report.update(identical_settle_ticks=1200, verified_commands_per_run=len(data["time"]),
                          changed_500hz_ticks=changed)
        report[name] = dict(replay_sha256=row["replay_sha256"], lower_motion=lower_motion(data))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    save(args.root/"pair.json", verify(args.source, args.root))
