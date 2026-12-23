"""Independent, offline grading of the basket extraction test. All positions are in metres."""
import numpy as np

from .intersections import box_intrusion, diagnostics
from .scene import Station


def stages(time, xyz, split, forces, jaws, finger_half, station):
    """Distinguish a lift, a controlled release and a lucky landing after slip."""
    lower, upper = xyz[:, :split], xyz[:, split:]
    hold = (time >= 1.60) & (time <= 1.82)
    carry = (time >= 1.60) & (time <= 2.98)
    end = time >= 3.70
    start = np.searchsorted(time, .40)
    pad = station.boxes()[-1]

    def inside(p):
        return bool((np.abs(p[..., 0]) <= station.half_x).all()
                    and (np.abs(p[..., 1]) <= station.half_y).all()
                    and p[..., 2].min() >= 0 and p[..., 2].max() < station.rim)

    valid_start = inside(xyz[start]) and upper[start, :, 2].mean() > lower[start, :, 2].mean()
    retained = inside(lower[start:])
    clearance = upper[hold, :, 2].min() - station.rim
    # Rigid-side force is signed. Require opposing reactions on both jaws.
    opposing = np.minimum(-forces[:, 1, 0, 0], forces[:, 1, 1, 0])
    lost = np.flatnonzero(carry & (opposing < .001))
    held = not len(lost)
    # Require support on the pad throughout the last 200 ms after withdrawal.
    z = upper[end, :, 2].min(axis=1)
    landed = bool((np.abs(upper[end, :, :2] - pad[:2]) <= pad[3:5]).all()
                  and z.min() >= station.table - .001 and z.max() <= station.table + .012)
    released = bool(np.abs(forces[end]).max() < .001 and
                    (jaws[end, :, 2].min(axis=1) - finger_half[2] > upper[end, :, 2].max(axis=1)).all())
    movement = np.linalg.norm(lower[:, :, :2].mean(axis=1) - lower[start, :, :2].mean(axis=0), axis=1)
    extracted = bool(valid_start and retained and clearance > 0 and held and landed and released)
    return dict(start_in_basket=bool(valid_start), lower_retained=retained,
                lower_max_displacement_mm=float(movement.max()*1000),
                hold_clearance_mm=float(clearance*1000), held_until_open=held,
                first_lost_contact_s=float(time[lost[0]]) if len(lost) else None,
                peak_jaw_force_N=float(np.linalg.norm(forces[:, 1], axis=-1).max()),
                on_table=landed, released=released, controlled_transfer=extracted)


def strain_history(xyz, rest, faces):
    """Per-frame maximum ratio and p99 absolute strain with bounded scratch space."""
    # Each physical edge contributes once, including the seams.
    pairs = np.column_stack([faces.ravel(), np.roll(faces, 1, axis=1).ravel()])
    i, j = np.unique(np.sort(pairs, axis=1), axis=0).T
    rest_lengths = np.linalg.norm(rest[i] - rest[j], axis=1)
    if rest_lengths.min() <= 0:
        raise ValueError("degenerate rest edge")
    history = np.empty((len(xyz), 2))
    for start in range(0, len(xyz), 256):
        frames = xyz[start:start+256]
        ratio = np.linalg.norm(frames[:, i] - frames[:, j], axis=2) / rest_lengths
        rows = history[start:start+len(frames)]
        rows[:, 0] = ratio.max(axis=1)
        rows[:, 1] = np.percentile(np.abs(ratio-1), 99, axis=1)
    return history


def strain(xyz, rest, faces):
    ratio, p99 = strain_history(xyz, rest, faces).max(axis=0)
    return dict(peak_edge_ratio=float(ratio), peak_p99_abs_strain=float(p99))


def score(data):
    """Score all simulation steps. Never count a partial trajectory as a success."""
    time, xyz, forces = data["time"], data["xyz"], data["jaw_forces"]
    hz = int(data["hz"])
    if hz <= 0 or len(time) != round(3.90*hz)+1 or not np.allclose(time, np.arange(len(time))/hz):
        raise ValueError("incomplete or nonuniform trial")
    if len(xyz) != len(time) or forces.shape != (len(time), 2, 2, 3) or not np.isfinite(forces).all():
        raise ValueError("invalid frame or force data")
    boxes, offsets, faces = data["boxes"], data["offsets"], data["triangles"]
    jaw, half = data["jaws"], data["finger_half"]
    station = Station()
    if len(offsets) != 3 or not np.allclose(boxes, station.boxes()):
        raise ValueError("expected the two-shirt basket fixture")
    centers = np.broadcast_to(boxes[None, :, :3], (len(time), len(boxes), 3))
    result = diagnostics(xyz, faces, offsets)
    result.update(strain(xyz, data["rest"], faces))
    result.update(stages(time, xyz, offsets[1], forces, jaw, half, station))
    result["jaw_intrusion_mm"] = 1000 * box_intrusion(xyz, faces, jaw, half)
    result["station_intrusion_mm"] = 1000 * box_intrusion(xyz, faces, centers, boxes[:, 3:])
    result["peak_contacts"] = data["peak_contacts"].tolist()
    result["contact_capacity"] = data["contact_capacity"].tolist()
    result["buffers_clear"] = bool((data["peak_contacts"] < data["contact_capacity"]).all())
    result["geometry_ok"] = (
        result["buffers_clear"] and result["inter_crossing_frames"] == result["self_crossing_frames"] == 0
        and max(result["jaw_intrusion_mm"], result["station_intrusion_mm"]) < 3
        and result["peak_edge_ratio"] <= 2.5 and result["peak_p99_abs_strain"] <= .15
    )
    result["clean_transfer"] = result["controlled_transfer"] and result["geometry_ok"]
    return result
