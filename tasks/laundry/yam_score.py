"""Offline checks for the prepared one- and two-shirt YAM tests."""
import argparse
import json

import mujoco as mj
import numpy as np

from .intersections import diagnostics, _shrink_limit
from .score import strain
from .yam import station


def intrusion(m, qpos, xyz, faces):
    """Largest sampled intrusion into any oriented box, including fingertip bevels."""
    d = mj.MjData(m)
    ids = np.flatnonzero((m.geom_type == mj.mjtGeom.mjGEOM_BOX) & (m.geom_contype != 0))
    best = 0.
    for q, p in zip(qpos, xyz):
        d.qpos[:] = q
        mj.mj_forward(m, d)
        tri = p[faces]
        lo, hi = tri.min(axis=1), tri.max(axis=1)
        low, high = p.min(axis=0), p.max(axis=0)
        for i in ids:
            half = m.geom_size[i]
            if min(half) <= best:
                continue
            origin = d.geom_xpos[i]
            rot = d.geom_xmat[i].reshape(3, 3)
            ext = abs(rot) @ (half-best)
            if (high < origin-ext).any() or (low > origin+ext).any():
                continue
            mask = ((lo < origin+ext) & (hi > origin-ext)).all(axis=1)
            if mask.any():
                best = max(best, float(_shrink_limit((tri[mask]-origin) @ rot, half).max()))
    return best


def balance(data, indices, split):
    """Compare mean vertical hand load to cloth weight plus momentum change.

    Only valid for a freely suspended item with no other contacts.
    """
    if "particle_mass" in data:
        masses = np.asarray(data["particle_mass"], dtype=float).copy()
        if (masses.shape != (len(data["rest"]),) or not 0 <= split < len(masses)
                or not np.isfinite(masses).all() or (masses[split:] <= 0).any()):
            raise ValueError("invalid suspended particle masses")
        masses[:split] = 0.
    else:
        # Legacy YAM captures used uniform 0.20 kg/m² cloth.
        faces = data["faces"]
        faces = faces[faces[:, 0] >= split]
        tri = data["rest"][faces]
        area = .5*np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1)
        masses = np.zeros(len(data["rest"]))
        np.add.at(masses, faces, .20*area[:, None]/3)
    weight = 9.81*masses.sum()
    dt = data["time"][1]-data["time"][0]
    xyz = data["xyz"]

    def momentum(i):
        return masses @ (xyz[i, :, 2]-xyz[i-1, :, 2])/dt

    expected = weight+(momentum(indices[-1])-momentum(indices[0]-1))/(dt*len(indices))
    load = -data["wrench"][indices, :, 2].sum(axis=1).mean()
    return dict(weight_N=float(weight), expected_load_N=float(expected),
                reported_load_N=float(load), residual_weight_fraction=float(abs(load-expected)/weight))


def exit_clearance(item, faces):
    """Minimum height above the exit wall on triangles traversing its X interval.

    The wall spans the full depth of the basket. Conservatively count any
    fabric crossing that X interval, even beyond the basket ends.
    """
    edges = np.unique(np.sort(np.vstack([faces[:, [0, 1]], faces[:, [0, 2]],
                                         faces[:, [1, 2]]]), axis=1), axis=0)
    lowest = np.inf
    for frame in item:
        x, z = frame[:, 0], frame[:, 2]
        if x.max() < -.45 or x.min() > -.44:
            continue
        lowest = min(lowest, z[(x >= -.45) & (x <= -.44)].min(initial=np.inf))
        left, right = x[edges].T
        for plane in (-.45, -.44):
            i, j = edges[(left < plane) != (right < plane)].T
            fraction = (plane-x[i])/(x[j]-x[i])
            lowest = min(lowest, (z[i]+fraction*(z[j]-z[i])).min(initial=np.inf))
    return None if not np.isfinite(lowest) else float(1000*(lowest-.12))


def geometry_ok(report):
    """Use the existing cloth benchmark tolerances only on full-resolution checks."""
    return (report["geometry_stride"] == 1 and report["buffers_clear"]
            and report["arm_contact_steps"] == 0
            and report["inter_crossing_frames"] == report["self_crossing_frames"] == 0
            and report["box_intrusion_mm"] < 3.
            and report["peak_edge_ratio"] <= 2.5 and report["peak_p99_abs_strain"] <= .15)


def opposing_force(model, qpos, wrench, mask, hand="L"):
    """Minimum outward reaction along the selected gripper's two jaw axes."""
    first = {"L": 6, "R": 14}[hand]
    d = mj.MjData(model)
    fingers = [[model.body(hand+side+"_"+part).id for part in ("finger", "pad")]
               for side in ("left", "right")]
    forces = []
    for k in np.flatnonzero(mask):
        d.qpos[:] = qpos[k]
        mj.mj_forward(model, d)
        forces.append(min(wrench[k, ids, :3].sum(axis=0) @ d.xaxis[joint]
                          for joint, ids in enumerate(fingers, first)))
    return np.array(forces)


def score(data, stride=1):
    m = station()
    t, xyz, offsets, faces, qpos = (data[k] for k in ("time", "xyz", "offsets", "faces", "qpos"))
    pair = len(offsets) == 3
    layout = pair and len(t) in (6500, 8050) and "seed" not in data
    drop = "seed" in data
    shift = 2.2 if drop else 0.
    dt = m.opt.timestep
    duration = 8.4 + shift if pair else 4.
    if layout:
        duration = 16.1 if len(t) == 8050 else 13.
    if (len(offsets) not in (2, 3) or len(t) != round(duration/dt)
            or not np.allclose(t, dt*np.arange(1, len(t)+1), rtol=0., atol=1.e-8) or stride < 1):
        raise ValueError("incomplete episode")
    for name in ("xyz", "qpos", "site", "command", "wrench", "ctrl", "peak", "rigid_contacts"):
        if len(data[name]) != len(t) or not np.isfinite(data[name]).all():
            raise ValueError(name)
    held = (t >= 3.+shift) & (t <= 5.6+shift) if pair else (t >= 2.6) & (t <= 3.)
    end = t > t[-1]-.2
    item = xyz[:, offsets[-2]:]
    floor = .01
    report = dict(geometry_stride=stride,
                  max_tracking_mm=float(1000*np.linalg.norm(data["site"]-data["command"][:, 0, :3], axis=1).max()),
                  min_hold_height_mm=float(1000*item[held, :, 2].min()),
                  peak_contact_N=float(np.linalg.norm(data["wrench"][:, :, :3], axis=-1).max()),
                  arm_contact_steps=int(np.count_nonzero(data["rigid_contacts"])),
                  buffers_clear=bool((data["peak"] < [96, 128]).all()),
                  released=bool(abs(data["wrench"][end]).max() < .001 and
                                qpos[end, 6:8].sum(axis=1).min() > .09))
    if pair:
        after_settle = t >= (.6 if drop else 0.)
        lower = xyz[after_settle, :offsets[1]]
        upper_faces = faces[faces[:, 0] >= offsets[1]]-offsets[1]
        report["exit_clearance_mm"] = exit_clearance(item[after_settle], upper_faces)
        report.update(lower_retained=bool((abs(lower[:, :, :2]-[-.62, -.15]) <= [.18, .20]).all()
                                         and lower[:, :, 2].max() < .12 and lower[:, :, 2].min() >= floor-.001),
                      on_table=bool((abs(item[end, :, :2]) <= [.43, .35]).all()
                                    and item[end, :, 2].min() >= -.001
                                    and item[end, :, 2].min(axis=1).max() < .012))
    if pair:
        initial = xyz[np.searchsorted(t, .6)]
        report["initially_contained"] = bool((abs(initial[:, :2]-[-.62, -.15]) <= [.18, .20]).all()
                                             and initial[:, 2].min() > 0. and initial[:, 2].max() < .12)
    if layout:
        rest = data["rest"][offsets[1]:]
        report.update(before_spread=flatness(item[4199], rest), after_spread=flatness(item[-1], rest))
    window = np.flatnonzero((t > 3.1+shift) & (t <= 3.3+shift) if pair else (t > 2.8) & (t <= 3.))
    if item[window, :, 2].min() > (.12 if pair else .02):
        report.update(balance(data, window, offsets[-2]))
    grasp = (t >= 3.+shift) & (t <= 7.+shift) if pair else held
    opposing = opposing_force(m, qpos, data["wrench"], grasp)
    report["min_opposing_N"] = float(opposing[held[grasp]].min())
    lost = t[grasp][opposing < .001]
    report["first_lost_contact_s"] = float(lost[0]) if len(lost) else None
    report.update(strain(xyz, data["rest"], faces))
    report.update(diagnostics(xyz[::stride], faces, offsets))
    report["box_intrusion_mm"] = 1000*intrusion(m, qpos[::stride], xyz[::stride], faces)
    report["geometry_ok"] = geometry_ok(report)
    if pair:
        report["separated"] = bool(report["initially_contained"] and report["lower_retained"]
                                   and report["on_table"] and report["released"])
        report["held_until_open"] = report["first_lost_contact_s"] is None
    return report


def flatness(points, rest):
    """Rigid planar alignment, with no scale fit or correspondence changes."""
    source = rest[:, :2] - rest[:, :2].mean(axis=0)
    observed = points[:, :2] - points[:, :2].mean(axis=0)
    u, _, vt = np.linalg.svd(source.T @ observed)
    residual = observed - source @ (u @ vt)
    dist = np.linalg.norm(residual, axis=1)
    return dict(rms_mm=float(1000*np.sqrt(np.mean(dist**2))),
                p95_mm=float(1000*np.percentile(dist, 95)),
                height_mm=float(1000*np.ptp(points[:, 2])))


def score_towel(data, stride=1):
    t, xyz, rest, faces = (data[k] for k in ("time", "xyz", "rest", "faces"))
    # Total ticks -> (last spread/turn tick, last fold tick, long-axis fold, delivery).
    schedules = {
        1100: (1100, None, False, False), 2000: (2000, None, False, False),
        2100: (2100, None, False, False), 3850: (1100, 3850, False, False),
        5800: (1100, 5800, True, False), 6850: (1100, 3850, False, True),
        9100: (1100, 5800, True, True), 10350: (1100, 5800, True, True),
        10750: (1100, 3850, False, False), 11250: (2000, 6700, True, True),
    }
    if (len(t) not in schedules or stride < 1 or len(xyz) != len(t) or len(data["offsets"]) != 2
            or not np.allclose(t, np.arange(1, len(t)+1)*.002, rtol=0., atol=1.e-8)):
        raise ValueError("expected a complete towel fixture")
    end = t > t[-1]-.2
    result = dict(before=flatness(xyz[249], rest), after=flatness(xyz[-1], rest),
                  released=bool(abs(data["wrench"][end]).max() < .001),
                  arm_contact_steps=int(np.count_nonzero(data["rigid_contacts"])),
                  peak_contact_N=float(np.linalg.norm(data["wrench"][:, :, :3], axis=-1).max()),
                  geometry_stride=stride, buffers_clear=bool((data["peak"] < [96, 128]).all()))
    spread_tick, fold_tick, square, delivered = schedules[len(t)]
    if fold_tick is not None:
        from functools import partial
        from .yam_fold import alignment as measure
        alignment = partial(measure, square=square)
        result["spread"] = flatness(xyz[spread_tick-1], rest)
        result["fold"] = alignment(xyz[fold_tick-1])
        if len(t) == 10750:
            grid = xyz[-1].reshape(13, 25, 3)
            # Pair each short end with the adjacent quarter after folding back.
            pairs = (grid[:, :6]-grid[:, 12:6:-1], grid[:, -6:]-grid[:, 17:11:-1])
            result["tuck_p95_mm"] = [float(1000*np.percentile(np.linalg.norm(delta[:, :, :2], axis=-1), 95))
                                     for delta in pairs]
            result["extent_mm"] = (1000*np.ptp(xyz[-1], axis=0)).tolist()
        if delivered:
            result["after_transfer"] = alignment(xyz[-1])
            result["final_center_m"] = xyz[-1].mean(axis=0).tolist()
            result["inside_output"] = bool((abs(xyz[end, :, :2]-[.62, -.15]) <= [.18, .20]).all())
            result["on_table"] = bool((abs(xyz[end, :, :2]) <= [.8, .35]).all()
                                      and xyz[end, :, 2].min() >= -.001)
        result["max_fold_p95_after_release_mm"] = max(alignment(p)["p95_mm"] for p in xyz[end])
    result.update(strain(xyz, rest, faces))
    result.update(diagnostics(xyz[::stride], faces, data["offsets"]))
    result["box_intrusion_mm"] = 1000*intrusion(station(), data["qpos"][::stride], xyz[::stride], faces)
    result["geometry_ok"] = geometry_ok(result)
    return result


def score_load(data, stride=1):
    t, xyz, rest, faces = (data[k] for k in ("time", "xyz", "rest", "faces"))
    if len(t) != 400 or not np.allclose(t, np.arange(1, 401)*.002) or len(data["offsets"]) != 4:
        raise ValueError("expected a complete three-item drop")
    final = xyz[-1]
    result = dict(inside=bool((abs(final[:, :2]-[-.62, -.15]) < [.17, .19]).all()
                              and final[:, 2].min() >= .01 and final[:, 2].max() < .12),
                  final_extents_m=[final.min(axis=0).tolist(), final.max(axis=0).tolist()],
                  last_100ms_max_displacement_mm=float(1000*np.linalg.norm(final-xyz[-51], axis=1).max()),
                  arm_contact_steps=int(np.count_nonzero(data["rigid_contacts"])),
                  geometry_stride=stride, buffers_clear=bool((data["peak"] < [96, 128]).all()))
    result.update(strain(xyz, rest, faces))
    result.update(diagnostics(xyz[::stride], faces, data["offsets"]))
    result["box_intrusion_mm"] = 1000*intrusion(station(), data["qpos"][::stride], xyz[::stride], faces)
    result["geometry_ok"] = geometry_ok(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("capture")
    parser.add_argument("--stride", type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--towel", action="store_true")
    mode.add_argument("--mixed", action="store_true")
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be positive")
    evaluate = score_load if args.mixed else score_towel if args.towel else score
    with np.load(args.capture) as data:
        print(json.dumps(evaluate(data, args.stride), indent=2))
