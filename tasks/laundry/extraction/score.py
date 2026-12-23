"""Evaluate fixed-rate trajectories, independent of policy timing and pickup order."""
import numpy as np

from ..score import strain
from ..yam import station
from ..yam_audit import geometry_batches, location
from ..yam_score import exit_clearance, geometry_ok, opposing_force

SETTLE = 300
WINDOW = 100


def placement(xyz, offsets, wrench, factor=1):
    settle, window = SETTLE*factor, WINDOW*factor
    if len(offsets) != 3 or offsets[0] != 0 or offsets[-1] != xyz.shape[1] or min(np.diff(offsets)) <= 0:
        raise ValueError("expected two independent garments")
    items = np.split(xyz, offsets[1:2], axis=1)
    start = [location(x[settle-window:settle]) for x in items]
    end = [location(x[-window:]) for x in items]
    landed = [i for i, region in enumerate(end) if region == "work_surface"]
    retained = [i for i, x in enumerate(items) if location(x[settle-1:]) == "basket"]
    released = bool(np.max(np.abs(wrench[-window:, :, :3])) < .001)
    ready = start == ["basket", "basket"]
    single = len(landed) == len(retained) == 1 and landed != retained
    return dict(start=start, end=end, landed=landed, retained=retained,
                initially_contained=ready, released=released,
                separated=ready and single and released)


def crossing_ticks(held, x):
    """Longest uninterrupted outward pinch spanning both wall faces."""
    edges = np.flatnonzero(np.diff(np.r_[False, held, False]))
    return max((int(end-start) for start, end in edges.reshape(-1, 2)
                if x[start] <= -.45 and x[end-1] >= -.44), default=0)


def grip(data, item, factor=1):
    # A short pinch elsewhere in the basket must not qualify a later fling.
    model = station()
    evidence = []
    for side, site in (("L", "site"), ("R", "right_site")):
        tip = data[site]
        mask = (abs(tip[:, 0]+.445) <= .06) & (tip[:, 2] > .12)
        near = np.linalg.norm(item[mask]-tip[mask, None], axis=2).min(axis=1) < .04
        forces = opposing_force(model, data["qpos"], data["wrench"], mask, side)
        held = np.zeros(len(tip), dtype=bool)
        held[mask] = near & (forces >= .001)
        evidence.append(crossing_ticks(held, tip[:, 0])*2/factor)
    return evidence


def verdict(r):
    r["controlled"] = bool(r["separated"] and max(r["pinch_ms"]) >= 50
                           and r["clearance_mm"] is not None and r["clearance_mm"] >= 0)
    r["geometry_ok"] = bool(geometry_ok(r) and r["capsule_intrusion_mm"] < 3.)
    r["success"] = r["controlled"] and r["geometry_ok"]
    return r


def score(data, *, physics_hz=500):
    if physics_hz not in (500, 1000, 2000):
        raise ValueError("unsupported score frequency")
    factor = physics_hz//500
    settle = SETTLE*factor
    t, x, faces, offsets = (data[k] for k in ("time", "xyz", "faces", "offsets"))
    if (len(t) < settle+WINDOW*factor or
            not np.allclose(t, np.arange(1, len(t)+1)/physics_hz, rtol=0., atol=1.e-8)):
        raise ValueError("incomplete or nonuniform trajectory")
    for name in ("xyz", "wrench", "qpos", "command", "peak", "rigid_contacts", "site", "right_site"):
        if len(data[name]) != len(t) or not np.isfinite(data[name]).all():
            raise ValueError(name)
    r = placement(x, offsets, data["wrench"], factor)
    r.update(frames=len(t), duration_s=round(float(t[-1]), 3), geometry_stride=1,
             buffers_clear=bool((data["peak"] < [96, 128]).all()),
             arm_contact_steps=int(np.count_nonzero(data["rigid_contacts"])),
             pinch_ms=[0, 0], clearance_mm=None, items=[])
    for i, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])):
        item = x[:, lo:hi]
        triangles = faces[(faces[:, 0] >= lo) & (faces[:, 0] < hi)]-lo
        row = strain(item, data["rest"][lo:hi], triangles)
        row["max_center_height_mm"] = float(item[settle:, :, 2].mean(axis=1).max()*1000)
        row["pinch_ms"] = grip(data, item, factor)
        row["clearance_mm"] = exit_clearance(item[settle-1:], triangles)
        r["items"].append(row)
        if r["landed"] == [i]:
            r.update(pinch_ms=row["pinch_ms"], clearance_mm=row["clearance_mm"])
    for key in ("peak_edge_ratio", "peak_p99_abs_strain"):
        r[key] = max(item[key] for item in r["items"])
    r.update(geometry_batches(data["qpos"], x, faces, offsets, 1))
    return verdict(r)
