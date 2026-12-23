"""Verify paired starts and summarize every attempt, including simulation failures."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .control import DECISION_S
from .extract import SPLITS
from .score import strain

COLUMNS = ("split", "seed", "controller", "matched", "settle_iterations", "settle_steps", "iterations",
           "impact_strain", "settling_drift_mm", "settling_speed_mm_s", "upper_p99_height_mm",
           "peak_midpoint_accel_m_s2", "peak_gap_speed_m_s", "peak_squeeze_N",
           "x", "y", "on_table", "lower_retained",
           "held_until_open", "controlled_transfer", "geometry_ok", "clean_transfer",
           "peak_p99_abs_strain", "pre_action_strain", "action_strain", "peak_jaw_force_N", "hold_clearance_mm", "first_lost_contact_s",
           "self_crossing_frames", "inter_crossing_frames", "jaw_intrusion_mm", "station_intrusion_mm",
           "simulation_s", "error")


def schedule(data):
    """Older captures used the same number of iterations throughout."""
    steps = round(DECISION_S * int(data["hz"]))
    iterations = int(data["iterations"])
    settling = int(data.get("settle_iterations", iterations))
    if int(data.get("settle_steps", steps)) != steps or min(settling, iterations) < 1:
        raise ValueError("invalid settling schedule")
    return settling, steps, iterations


def verify_load(left, right):
    for field in ("case", "seed", "solver", "hz", "iterations", "time", "boxes", "finger_half",
                  "triangles", "offsets", "rest", "contact_capacity"):
        if not np.array_equal(left[field], right[field]):
            raise ValueError(f"unmatched {field}")
    if not np.array_equal(left["xyz"][0], right["xyz"][0]):
        raise ValueError("unmatched initial cloth positions")


def verify_pair(fixed, depth):
    """The two runs must be identical through the decision, before any new command."""
    verify_load(fixed, depth)
    if schedule(fixed) != schedule(depth):
        raise ValueError("unmatched settling schedule")
    step = round(DECISION_S * int(depth["hz"]))
    if int(depth["decision_step"]) != step:
        raise ValueError("unexpected decision time")
    for field in ("jaws", "xyz", "jaw_forces"):
        if not np.array_equal(fixed[field][:step+1], depth[field][:step+1]):
            raise ValueError(f"unmatched {field} before decision")


def phase_strain(capture):
    """Separate problems during the common drop from problems after policy control."""
    start = round(DECISION_S * int(capture["hz"])) + 1
    xyz, rest, faces = capture["xyz"], capture["rest"], capture["triangles"]
    return dict(pre_action_strain=strain(xyz[:start], rest, faces)["peak_p99_abs_strain"],
                action_strain=strain(xyz[start:], rest, faces)["peak_p99_abs_strain"])


def settling_metrics(capture):
    """Measure impact and residual motion without changing the full-episode grade."""
    hz = int(capture["hz"])
    stop = round(DECISION_S * hz) + 1
    xyz = capture["xyz"][:stop]
    impact = strain(xyz[round(.16*hz):], capture["rest"], capture["triangles"])
    drift = xyz[-1] - xyz[-1-round(.10*hz)]
    velocity = np.diff(xyz[-1-round(.05*hz):], axis=0) * hz
    upper = xyz[-1, int(capture["offsets"][1]):]
    return dict(impact_strain=impact["peak_p99_abs_strain"],
                upper_p99_height_mm=float(np.percentile(upper[:, 2], 99)) * 1000,
                settling_drift_mm=float(np.linalg.norm(drift, axis=-1).mean()) * 1000,
                settling_speed_mm_s=float(np.linalg.norm(velocity, axis=-1).mean()) * 1000)


def gripper_metrics(capture):
    """Audit the imposed motion and measured squeeze independently of the grade."""
    hz = int(capture["hz"])
    jaws = capture["jaws"].astype(float)
    acceleration = np.diff(jaws.mean(axis=1), n=2, axis=0) * hz**2
    gap_speed = np.diff(jaws[:, 1, 0] - jaws[:, 0, 0]) * hz
    # Same signed mean as the regulator, including loads on both garments.
    force_x = capture["jaw_forces"][:, :, :, 0].sum(axis=1)
    squeeze = (force_x[:, 1] - force_x[:, 0]) / 2
    return dict(peak_midpoint_accel_m_s2=float(np.linalg.norm(acceleration, axis=-1).max()),
                peak_gap_speed_m_s=float(np.abs(gap_speed).max()),
                peak_squeeze_N=float(squeeze.max()))


def collect(root, split):
    rows = []
    names = ("fixed", "depth") if split == "test" else ("depth",)
    policy_sources = {}
    expected_schedule = None
    for seed in SPLITS[split]:
        pair = {}
        files = {}
        for name in names:
            base = root / split / name / f"nedo-drop-{seed}"
            row = json.loads(base.with_suffix(".json").read_text())
            # The original fixed-trajectory runner predates split/controller fields.
            if (row["solver"] != "nedo" or row["case"] != "drop" or row["seed"] != seed
                    or row.get("controller", "fixed") != name or row.get("split", split) != split):
                raise ValueError(f"inconsistent trial metadata at {base}")
            if "sources" in row and policy_sources.setdefault(name, row["sources"]) != row["sources"]:
                raise ValueError(f"source changed during {split}/{name}")
            if expected_schedule is None:
                expected_schedule = schedule(row)
            if schedule(row) != expected_schedule:
                raise ValueError(f"settling schedule changed at {base}")
            row["settle_iterations"], row["settle_steps"], _ = expected_schedule
            if "error" not in row:
                files[name] = base.with_suffix(".npz")
                if not files[name].is_file():
                    raise FileNotFoundError(files[name])
            pick = row.get("pick", {})
            pair[name] = dict(row, split=split, controller=name, x=pick.get("x"), y=pick.get("y"))
        for name, path in files.items():
            with np.load(path) as capture:
                if (int(capture["seed"]) != seed or str(capture.get("controller", "fixed")) != name
                        or schedule(capture) != expected_schedule):
                    raise ValueError(f"capture and report disagree at {path}")
                phases = phase_strain(capture)
                if not np.isclose(max(phases.values()), pair[name]["peak_p99_abs_strain"]):
                    raise ValueError(f"strain and report disagree at {path}")
                pair[name].update(phases, **settling_metrics(capture), **gripper_metrics(capture))
        if len(files) == 2:
            with np.load(files["fixed"]) as a, np.load(files["depth"]) as b:
                verify_pair(a, b)
            for row in pair.values():
                row["matched"] = True
        rows.extend(pair.values())
    return rows


def verify_rerun(baseline, root, rows):
    """Compare initial conditions across solver settings, allowing the cloth to settle differently."""
    for row in rows:
        name = row["controller"]
        base = Path(row["split"]) / name / f"nedo-drop-{row['seed']}"
        reference = json.loads((baseline / base).with_suffix(".json").read_text())
        if reference["versions"] != row["versions"]:
            raise ValueError(f"package versions changed at {base}")
        for module in ("scene", "score", "intersections", "depth", "control", "camera"):
            if "sources" in reference and reference["sources"][module] != row["sources"][module]:
                raise ValueError(f"{module} changed at {base}")
        if "error" in row or "error" in reference:
            continue
        path = base.with_suffix(".npz")
        with np.load(baseline / path) as old, np.load(root / path) as new:
            verify_load(old, new)
            stop = None if name == "fixed" else row["settle_steps"] + 1
            if not np.array_equal(old["jaws"][:stop], new["jaws"][:stop]):
                raise ValueError(f"changed prescribed jaw motion at {base}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--split", choices=SPLITS, default="test")
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--baseline", type=Path, help="verify matched loads and include the prior schedule")
    args = parser.parse_args()
    rows = collect(args.root, args.split)
    if args.baseline:
        previous = collect(args.baseline, args.split)
        if previous[0]["settle_iterations"] == rows[0]["settle_iterations"]:
            parser.error("--baseline requires a different number of settling iterations")
        verify_rerun(args.baseline, args.root, rows)
        rows = previous + rows
    if args.csv:
        with args.csv.open("w", newline="") as out:
            writer = csv.DictWriter(out, COLUMNS, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    for iterations, name in sorted({(r["settle_iterations"], r["controller"]) for r in rows}):
        attempts = [r for r in rows if r["controller"] == name and r["settle_iterations"] == iterations]
        counts = {k: sum(bool(r.get(k)) for r in attempts)
                  for k in ("on_table", "controlled_transfer", "clean_transfer", "error")}
        print(iterations, "settling iterations", name, len(attempts), "attempts", counts)


if __name__ == "__main__":
    main()
