"""Recompute station diagnostics from matching raw practice captures, never grant export."""
import argparse
import json
from pathlib import Path

import numpy as np

from ..extraction.run import VERSION, checksum, save
from ..yam_cloth import Episode
from ..yam_score import balance
from .station import audit, interpolate_commands


def compare(reference, replay):
    hz = int(replay.get("physics_hz", 500))
    if hz not in (500, 1000, 2000):
        raise ValueError("invalid replay rate")
    factor = hz//500
    if factor > 1:
        times = np.asarray(replay["time"])
        if (len(times) != factor*len(reference["time"])
                or not np.allclose(times, np.arange(1, len(times)+1)/hz, rtol=0., atol=1.e-8)
                or not np.allclose(times[factor-1::factor], reference["time"], rtol=0., atol=1.e-8)):
            raise ValueError("mismatched time in replay")
        if not np.array_equal(interpolate_commands(reference["command"], factor), replay["command"]):
            raise ValueError("mismatched command in replay")
        replay = {**replay, **{k:replay[k][factor-1::factor] for k in Episode.fields},
                  "time":reference["time"]}
    for field in ("seed", "initial", "rest", "faces", "offsets", "time", "command"):
        if not np.array_equal(reference[field], replay[field]):
            raise ValueError(f"mismatched {field} in replay")
    return [k for k in Episode.fields if not np.array_equal(reference[k], replay[k])]


def diagnostics(data, result):
    """Expose support fluctuations and signed landing margins without changing gates."""
    hz = int(data.get("physics_hz", 500))
    window = hz//5
    split = int(data["offsets"][1])
    if result["free_hold"] is not None:
        end = round(5.5*hz)
        parts = np.split(np.arange(end-window, end), 4)
        result["hold_quarters"] = [balance(data, idx, split) for idx in parts]
    lower_top = data["xyz"][round(.6*hz)-1:, :split, 2].max(axis=1)
    result["lower_max_z_mm"] = float(1000*lower_top.max())
    result["lower_at_or_above_rim_ms"] = float(1000*np.count_nonzero(lower_top >= .12)/hz)
    upper = data["xyz"][-window:, split:]
    result["xy_margin_mm"] = (1000*(np.array([.43, .35])-abs(upper[..., :2]).max(axis=(0, 1)))).tolist()
    result["final_top_mm"] = float(1000*upper[-1, :, 2].max())


def review(source, output, folders):
    with np.load(source, allow_pickle=False) as f:
        ref = dict(f)
    if (str(ref["benchmark"]) != VERSION or str(ref["split"]) != "practice"
            or int(ref["seed"]) != 1001 or len(ref["time"]) != 5400):
        raise ValueError("expected v1 practice 000")
    sha = checksum(source)
    output.mkdir(parents=True, exist_ok=True)
    if not folders:
        save(output/"reference.json", dict(source_sha256=sha, seed=int(ref["seed"]),
             backend=str(ref.get("backend", "vbd")), iterations=int(ref["iterations"]), **audit(ref)))
    for folder in folders:
        info = json.loads((folder/"audit.json").read_text())
        path = folder/"replay.npz"
        with np.load(path, allow_pickle=False) as f:
            data = dict(f)
        if info["source_sha256"] != sha or any(data[k].item() != info[k]
                for k in ("seed", "iterations", "backend", "epsilon")):
            raise ValueError("mismatched replay metadata")
        hz = int(data.get("physics_hz", 500))
        if hz != info.get("physics_hz", 500):
            raise ValueError("mismatched physics rate")
        differences = compare(ref, data)
        fields = ("backend", "iterations", "epsilon", "seed", "wall_seconds", "source_sha256")
        result = {k:info[k] for k in fields}
        result.update(physics_hz=hz, replay_sha256=checksum(path), differing_fields=differences, **audit(data))
        diagnostics(data, result)
        save(output/f"{folder.name}.json", result)
        print(folder.name, result["success"], result["free_hold"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("folders", nargs="*", type=Path)
    args = parser.parse_args()
    review(args.source, args.output, args.folders)
