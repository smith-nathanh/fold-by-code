"""Offline, per-item accounting for the persistent mixed-load experiment."""
import argparse
import json
import numpy as np

from .yam import station
from .score import strain_history
from .yam_robot_audit import capsule_intrusion, motion_stats, rigid_clearance
from .yam_footprint import material_metrics, stack_profile
from .yam_score import diagnostics, exit_clearance, flatness, geometry_ok, intrusion, opposing_force, strain

ITEMS = ("shirt", "shorts", "towel")


def location(points):
    """Whole-mesh location over a time interval. Require table support for landing."""
    xy, z = points[..., :2], points[..., 2]
    if ((abs(xy-[-.62, -.15]) <= [.17, .19]).all() and z.min() >= .009
            and z.max() < .12):
        return "basket"
    if (abs(xy-[.62, -.15]) <= [.18, .20]).all() and z.min() >= -.001:
        return "output_region"
    if ((abs(xy) <= [.43, .35]).all() and z.min() >= -.001
            and z.min(axis=1).max() <= .012):
        return "work_surface"
    return "other"


def account(xyz, offsets, rest, ends, stages, wrench):
    if (len(offsets) != 4 or offsets[0] != 0 or offsets[-1] != xyz.shape[1]
            or np.any(np.diff(offsets) <= 0)):
        raise ValueError("mixed episode requires three separate meshes")
    if (not len(ends) or len(ends) != len(stages) or ends[0] != 400 or ends[-1] != len(xyz)
            or np.any(np.diff(ends) < 100)):
        raise ValueError("incomplete stage history")
    events = []
    for name, k in zip(stages, ends):
        rows = {}
        for item, lo, hi in zip(ITEMS, offsets[:-1], offsets[1:], strict=True):
            points = xyz[k-100:k, lo:hi]
            rows[item] = dict(region=location(points),
                              center_m=points[-1].mean(axis=0).tolist(),
                              extent_m=np.ptp(points[-1], axis=0).tolist(),
                              motion_mm=float(np.linalg.norm(points[-1]-points[0], axis=1).max()*1000),
                              flatness=flatness(points[-1], rest[lo:hi]))
        released = bool(np.max(np.abs(wrench[k-100:k, :, :3])) < .001)
        events.append(dict(stage=str(name), end_step=int(k), no_hand_force=released, items=rows))
    return events


def transfer_account(xyz, faces, offsets, before, after):
    """Track every other garment throughout one attempt, including prior deliveries."""
    retained, landed, clearance, disturbed = [], [], {}, []
    basket = [key for key, row in before["items"].items() if row["region"] == "basket"]
    for item, lo, hi in zip(ITEMS, offsets[:-1], offsets[1:], strict=True):
        movement = xyz[before["end_step"]-1:after["end_step"], lo:hi]
        if item in basket:
            if location(movement) == "basket":
                retained.append(item)
            if after["items"][item]["region"] == "work_surface":
                landed.append(item)
            use = (faces[:, 0] >= lo) & (faces[:, 0] < hi)
            clearance[item] = exit_clearance(movement, faces[use]-lo)
        elif (before["items"][item]["region"] != "output_region"
              or location(movement) != "output_region"):
            disturbed.append(item)
    return dict(retained=retained, landed=landed, exit_clearance_mm=clearance,
                disturbed=disturbed, separated=bool(len(retained) == len(basket)-1
                and len(landed) == 1 and not disturbed and after["no_hand_force"]))


def check_transfers(data, events, model):
    """Use the same checks for successive pickups, with times relative to each approach."""
    xyz, faces, offsets, t = (data[k] for k in ("xyz", "faces", "offsets", "time"))
    reports = []
    for before, after in zip(events, events[1:]):
        name = after["stage"]
        if name not in ("first_transfer", "high_transfer", "drape", "end_pull",
                        "leg_transfer", "gather_leg", "clamp_leg", "shirt_transfer", "sleeve_transfer"):
            continue
        row = transfer_account(xyz, faces, offsets, before, after)
        # End pickup spends a second moving the left arm out of view.
        start = t[before["end_step"]-1] + (5.6 if name == "end_pull" else 4.6)
        stop = t[after["end_step"]-1]-1.4
        grip = (t >= start-1.e-8) & (t <= stop+1.e-8)
        if not grip.any():
            raise ValueError("missing transport interval")
        loads = opposing_force(model, data["qpos"], data["wrench"], grip)
        lost = t[grip][loads < .001]
        row.update(held_until_open=not len(lost), min_opposing_N=float(loads.min()),
                   first_lost_contact_s=float(lost[0]) if len(lost) else None)
        reports.append(row)
    return reports


def item_strain(events, xyz, rest, faces, offsets):
    """Expose localized strain even when the other two garments are stationary."""
    for item, lo, hi in zip(ITEMS, offsets[:-1], offsets[1:], strict=True):
        use = (faces[:, 0] >= lo) & (faces[:, 0] < hi)
        history = strain_history(xyz[:, lo:hi], rest[lo:hi], faces[use]-lo)
        start = 0
        for event in events:
            end = event["end_step"]
            segment = history[start:end]
            worst = int(segment[:, 1].argmax())
            event["items"][item].update(
                peak_edge_ratio=float(segment[:, 0].max()),
                peak_p99_abs_strain=float(segment[worst, 1]),
                peak_strain_step=start+worst+1)
            start = end


def grip_history(events, data, model):
    """Record bilateral contact during each sustained narrow command.

    Timing comes from the commanded trajectory. A pad closing on air must
    stay in the denominator even if no measured contact ever occurs.
    """
    cmd, q, wrench, time = (data[k] for k in ("command", "qpos", "wrench", "time"))
    start = 0
    for event in events:
        end = event["end_step"]
        event["pinches"] = []
        for side, hand in enumerate(("L", "R")):
            gap = cmd[start:end, side, 3]
            narrow = (gap <= .012) & (np.abs(np.diff(gap, prepend=gap[0])) < 1.e-8)
            edges = np.flatnonzero(np.diff(np.r_[False, narrow, False]))
            for lo, hi in edges.reshape(-1, 2):
                if hi-lo < 100:
                    continue
                part = slice(start+lo, start+hi)
                loads = opposing_force(model, q[part], wrench[part], np.ones(hi-lo, bool), hand)
                contact = loads >= .001
                measured = q[part, 6+8*side:8+8*side].sum(axis=1)
                event["pinches"].append(dict(hand=hand, start_s=float(time[part][0]),
                    end_s=float(time[part][-1]), min_gap_mm=float(measured.min()*1000),
                    contact_fraction=float(contact.mean()), min_opposing_N=float(loads.min())))
        start = end


def delivery_history(events, xyz, offsets):
    """Report overhang and loss of earlier placements, including between stages."""
    rows = {}
    for name, lo, hi in zip(ITEMS, offsets[:-1], offsets[1:], strict=True):
        item = events[-1]["items"][name]
        delivered = next((e for e in events if e["items"][name]["region"] == "output_region"), None)
        final = xyz[-100:, lo:hi]
        overhang = np.abs(final[:, :, :2]) - [.80, .35]
        bay = np.abs(final[:, :, :2]-[.62, -.15]) - [.18, .20]
        row = dict(region=item["region"],
                   bay_overhang_mm=max(0., 1000*float(bay.max())),
                   table_overhang_mm=max(0., 1000*float(overhang.max())),
                   first_in_bay_step=None, first_left_bay_step=None)
        if delivered:
            start = delivered["end_step"]-1
            row["first_in_bay_step"] = start+1
            for i in range(start, len(xyz), 512):
                p = xyz[i:i+512, lo:hi]
                outside = (abs(p[:, :, :2]-[.62, -.15]) > [.18, .20]).any(axis=2)
                failed = np.flatnonzero((outside | (p[:, :, 2] < -.001)).any(axis=1))
                if failed.size:
                    row["first_left_bay_step"] = i+int(failed[0])+1
                    break
        rows[name] = row
    return rows


def _geometry_batch(job):
    start, q, x, faces, offsets = job
    model = station()
    result = diagnostics(x, faces, offsets)
    result["box_intrusion_mm"] = 1000*intrusion(model, q, x, faces)
    result["capsule_intrusion_mm"] = 1000*capsule_intrusion(model, q, x, faces)
    return start, result


def geometry_batches(q, x, faces, offsets, workers):
    """Parallelize independent frames, preserving global sampled-frame indices."""
    if workers < 1 or len(x) != len(q) or not len(x):
        raise ValueError("expected matching frames and at least one worker")
    if workers == 1:
        return _geometry_batch((0, q, x, faces, offsets))[1]
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    # Keep each IPC message small even for a multi-minute load.
    size = min(512, (len(x)+workers-1)//workers)
    jobs = ((i, q[i:i+size], x[i:i+size], faces, offsets) for i in range(0, len(x), size))
    out = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for start, row in pool.map(_geometry_batch, jobs):
            for key, value in row.items():
                if key.endswith("_first_crossing_frame"):
                    if out.get(key) is None:
                        out[key] = None if value is None else start+value
                elif key.endswith("_crossing_frames"):
                    out[key] = out.get(key, 0)+value
                else:
                    out[key] = max(out.get(key, 0), value)
    return out


def audit(data, stride=1, workers=1):
    t, xyz, offsets, rest, faces = (data[k] for k in ("time", "xyz", "offsets", "rest", "faces"))
    if (stride < 1 or len(t) != len(xyz)
            or not np.allclose(t, np.arange(1, len(t)+1)*.002, rtol=0., atol=1.e-8)):
        raise ValueError("invalid episode timing or stride")
    for key in ("qpos", "xyz", "wrench", "peak", "rigid_contacts", "command"):
        if len(data[key]) != len(t) or not np.isfinite(data[key]).all():
            raise ValueError(key)
    model = station()
    ends = data["stage_ends"]
    events = account(xyz, offsets, rest, ends, data["stages"], data["wrench"])
    item_strain(events, xyz, rest, faces, offsets)
    grip_history(events, data, model)
    arrival = []
    for event in events:
        layers = {}
        for item, lo, hi in zip(ITEMS, offsets[:-1], offsets[1:], strict=True):
            use = (faces[:, 0] >= lo) & (faces[:, 0] < hi)
            if event["items"][item]["region"] == "output_region":
                if item not in arrival:
                    arrival.append(item)
                layers[item] = (item, xyz[event["end_step"]-1, lo:hi], faces[use]-lo)
            event["items"][item].update(material_metrics(
                xyz[event["end_step"]-1, lo:hi], rest[lo:hi], faces[use]-lo))
        event["missing_from_output"] = [name for name in arrival if name not in layers]
        # Never treat an upper layer as supported directly by the table if
        # the garment underneath it has slid out of the scoring region.
        event["stack"] = [] if event["missing_from_output"] else stack_profile(
            [layers[name] for name in arrival])
    report = dict(stages=events, geometry_stride=stride,
                  seed=int(data["seed"]), iterations=int(data["iterations"]),
                  frames=len(t), duration_s=float(t[-1]),
                  legacy_branch=bool("legacy_branch" in data and data["legacy_branch"]),
                  arm_contact_steps=int(np.count_nonzero(data["rigid_contacts"])),
                  buffers_clear=bool((data["peak"] < [96, 128]).all()))
    transfers = check_transfers(data, events, model)
    report["started_in_basket"] = all(
        row["region"] == "basket" for row in events[0]["items"].values())
    if transfers and not report["started_in_basket"]:
        transfers[0]["separated"] = False
    report["transfers"] = transfers
    if transfers:
        # Keep the original first extraction fields for existing reports.
        report.update(transfers[0])
    report["all_in_bay"] = len(events[-1]["stack"]) == len(ITEMS)
    report["delivery_history"] = delivery_history(events, xyz, offsets)
    report["landed_order"] = [name for attempt in transfers for name in attempt["landed"]]
    report["each_landed_once"] = sorted(report["landed_order"]) == sorted(ITEMS)
    report["item_strain_violations"] = [
        dict(stage=e["stage"], item=name, step=row["peak_strain_step"],
             peak_p99_abs_strain=row["peak_p99_abs_strain"])
        for e in events for name, row in e["items"].items()
        if row["peak_p99_abs_strain"] > .15]
    report.update(strain(xyz, rest, faces))
    report.update(geometry_batches(data["qpos"][::stride], xyz[::stride], faces, offsets, workers))
    report["motion"] = motion_stats(model, data)
    report.update(rigid_clearance(model, data["qpos"]))
    report["geometry_ok"] = geometry_ok(report) and report["capsule_intrusion_mm"] < 3.
    report["per_item_geometry_ok"] = report["geometry_ok"] and not report["item_strain_violations"]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("capture")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1, help="CPU workers for geometry checks")
    args = parser.parse_args()
    with np.load(args.capture) as data:
        print(json.dumps(audit(data, args.stride, args.workers), indent=2))
