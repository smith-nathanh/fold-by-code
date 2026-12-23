"""Replay a frozen practice command stream from the initial drop on CPU."""
import argparse
from .backend import BACKENDS
from pathlib import Path
from time import perf_counter

import numpy as np

from ..yam_drop import settle
from ..yam_motion import interpolate
from ..yam_policy import edge_transfer
from ..yam import station
from ..score import strain_history
from ..yam_score import balance, opposing_force
from ..extraction.run import checksum, save
from ..extraction.score import score


def isolated(x, faces, split):
    """Conservative triangle bounds for the reference shirt, floor, walls and lower shirt."""
    upper, lower = x[:, split:], x[:, :split]
    # Twenty millimetres from walls. For cloth-cloth contact, require twice
    # the 5 mm physical interaction distance between triangle bounding boxes.
    if upper[..., 2].min() <= .03 or lower[..., 2].max() >= .12:
        return False
    top = x[:, faces[faces[:, 0] >= split]]
    low = top[top[..., 2].min(axis=-1) <= .14]
    if not (np.abs(low[..., :2]-[-.62, -.15]) < [.15, .17]).all():
        return False
    bottom = x[:, faces[faces[:, 0] < split]]
    for a, b in zip(bottom, top):
        b = b[b[:, :, 2].min(axis=1) <= a[..., 2].max()+.01]
        if len(b):
            delta = np.maximum(a.min(1)[:, None]-b.max(1), b.min(1)-a.max(1)[:, None])
            if np.any(np.linalg.norm(np.maximum(delta, 0.), axis=-1) <= .01):
                return False
    return True


def free_hold(data):
    """Find a 200 ms free hold inside the original 5.2–5.5 s pause."""
    split = int(data["offsets"][1])
    t = data["time"]
    idx = np.flatnonzero((t > 5.3+1.e-8) & (t <= 5.5+1.e-8))
    if len(idx) != int(data.get("physics_hz", 500))//5:
        return None
    window = slice(idx[0]-2, idx[-1]+1)
    x = data["xyz"][window]
    model = station()
    fingers = [model.body("L"+side+"_"+part).id for side in ("left", "right")
               for part in ("finger", "pad")]
    loads = data["wrench"][window, :, :3]
    if (not np.allclose(data["command"][window], data["command"][idx[0]])
            or not isolated(x, data["faces"], split)
            or abs(np.delete(loads, fingers, axis=1)).max() > .001
            or np.any(data["rigid_contacts"][window])
            or np.any(np.linalg.norm(data["wrench"][window, :, :3], axis=2).max(axis=1) < .001)):
        return None
    result = balance(data, idx, split)
    f = data["wrench"][idx, :, :3]
    gap = data["qpos"][idx, 6:8].sum(axis=1)
    normal = opposing_force(model, data["qpos"], data["wrench"], np.isin(np.arange(len(t)), idx))
    result.update(mean_min_jaw_force_N=float(normal.mean()),
                  min_jaw_force_std_N=float(normal.std()),
                  vertical_load_std_N=float(f[:, :, 2].sum(axis=1).std()),
                  half_sum_force_norms_N=float(np.linalg.norm(f, axis=2).sum(axis=1).mean()/2),
                  mean_gap_mm=float(gap.mean()*1000), gap_range_mm=float(np.ptp(gap)*1000))
    return result


def audit(data):
    report = score(data, physics_hz=int(data.get("physics_hz", 500)))
    faces = data["faces"]
    for i, (lo, hi) in enumerate(zip(data["offsets"][:-1], data["offsets"][1:])):
        subset = faces[(faces[:, 0] >= lo) & (faces[:, 0] < hi)]-lo
        history = strain_history(data["xyz"][:, lo:hi], data["rest"][lo:hi], subset)
        report["items"][i]["peak_strain_s"] = float(data["time"][history[:, 1].argmax()])
    report["free_hold"] = free_hold(data)
    report["force_ok"] = (report["free_hold"] is not None
                          and report["free_hold"]["residual_weight_fraction"] < .05)
    report["audit_success"] = report["success"] and report["force_ok"]
    return report


def interpolate_commands(command, factor):
    """Keep every recorded endpoint exact and interpolate only between observations."""
    if factor == 1:
        return command
    start = np.concatenate([command[:1], command[:-1]])
    out = np.empty((len(command)*factor, *command.shape[1:]), dtype=command.dtype)
    for i in range(1, factor):
        out[i-1::factor] = start+(command-start)*(i/factor)
    out[factor-1::factor] = command
    return out


def replan(view, settled):
    """Recompute the original policy's one depth-guided plan on the new drop."""
    plan = edge_transfer(view, squeeze=True, release=.16)
    previous = view["command"]
    commands = list(settled)
    for seconds, target in plan:
        commands.extend(interpolate([(0., previous), (seconds, target)], .002))
        previous = target
    commands.extend([previous]*100)
    return np.asarray(commands), [(seconds, target.tolist()) for seconds, target in plan]


def run(source, output, backend, iterations, epsilon, physics_hz=500, *,
        gates=None, replan_after=None):
    if backend == "nedo-layers":
        from .layer_gate import check
        if (gates is None or physics_hz != 2000 or iterations not in (64, 128)
                or epsilon != .01 or not check(gates)["ready"]):
            raise ValueError("inter-panel extraction requires all 48 independent checks")
    if replan_after is not None:
        import json
        prior = json.loads((replan_after/"audit.json").read_text())
        if (prior.get("replanned") or prior["source_sha256"] != checksum(source)
                or prior["backend"] != backend or prior["iterations"] != iterations
                or prior["physics_hz"] != physics_hz or prior["epsilon"] != epsilon):
            raise ValueError("first run the matching recorded commands")

    with np.load(source) as f:
        seed = int(f["seed"])
        if str(f["split"]) != "practice" or len(f["time"]) != 5400:
            raise ValueError("expected the v1 practice reference motion")
        command, initial = f["command"], f["initial"]
    frozen = command
    output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    e = settle(seed, iterations, backend=backend, epsilon=epsilon, warmup_iterations=iterations, physics_hz=physics_hz)
    np.testing.assert_array_equal(e.cloth.initial, initial)
    if replan_after is not None:
        with np.load(replan_after/"replay.npz") as prior:
            np.testing.assert_array_equal(prior["command"], interpolate_commands(frozen, physics_hz//500))
            np.testing.assert_array_equal(prior["xyz"][:len(e.frames)], np.asarray([f[3] for f in e.frames]))
        command, plan = replan(e.observe(), frozen[:300])
        if command.shape != frozen.shape:
            raise ValueError("changed reference duration")
        save(output/"plan.json", dict(plan=plan, different_ticks=int(
            np.any(abs(command-frozen) > 1.e-10, axis=(1, 2)).sum())))
    command = interpolate_commands(command, physics_hz//500)
    for cmd in command[len(e.frames):]:
        e._step(cmd)
    data = e.recording()
    np.testing.assert_array_equal(data["command"], command)
    seconds = perf_counter()-started
    np.savez(output/"replay.npz", **data, seed=seed)
    row = dict(replanned=replan_after is not None, physics_hz=physics_hz, backend=backend, iterations=iterations, epsilon=epsilon, seed=seed,
               source_sha256=checksum(source), wall_seconds=seconds, **audit(data))
    if backend == "nedo-layers":
        from .review import diagnostics
        diagnostics(data, row)
        row["replay_sha256"] = checksum(output/"replay.npz")
        row["max_command_change"] = np.max(abs(command[physics_hz//500-1::physics_hz//500]-frozen),
                                            axis=(0, 1)).tolist()
    save(output/"audit.json", row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("backend", choices=BACKENDS)
    p.add_argument("iterations", type=int)
    p.add_argument("--epsilon", type=float, default=.01)
    p.add_argument("--physics-hz", type=int, choices=(500, 1000, 2000), default=500)
    p.add_argument("--gates", type=Path)
    p.add_argument("--replan-after", type=Path)
    args = p.parse_args()
    run(args.source, args.output, args.backend, args.iterations, args.epsilon, args.physics_hz,
        gates=args.gates, replan_after=args.replan_after)
