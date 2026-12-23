"""Train-only edits to LeHome cloth rest meshes, before Isaac builds springs.

All dimensions are factors relative to one untouched source mesh. A change
keeps the same particle indices, faces, UVs and six scoring landmarks. A
geometric check cannot establish that a garment is stable or foldable in Isaac.
"""

import numpy as np


# Landmark pairs in success_distance order and indices of upper bounds.
# Zero minima are legal (e.g. Top_Short_Seen_3's shoulder width).
_TOP = ([(0, 4), (2, 3), (1, 5), (0, 1), (4, 5)], [0, 1, 2])
_SCORES = {
    "top_short": _TOP,
    "top_long": _TOP,
    "pant_short": ([(0, 1), (4, 5), (0, 4), (1, 5)], [0, 1]),
    "pant_long": ([(0, 4), (0, 2), (1, 3), (1, 5)], [0, 3]),
}


def factor_names(kind):
    """Return the supported multiplicative factors for this category."""
    if kind not in _SCORES:
        raise ValueError(f"unknown garment category {kind!r}")
    if kind.startswith("top_"):
        return ("size", "torso_width", "torso_length", "sleeve_width", "sleeve_length")
    return ("size", "waist_width", "leg_length", "leg_width", "taper")


def _unit(vector):
    length = np.linalg.norm(vector)
    if length < 1e-8:
        raise ValueError("degenerate garment landmarks")
    return vector / length


def _frame(marks):
    # LeHome's unposed garments can have considerable depth. Define the
    # longitudinal axis from the shoulders/waist to the hem in 3D.
    across = _unit(marks[1] - marks[0])
    down = marks[4:6].mean(axis=0) - marks[:2].mean(axis=0)
    down = _unit(down - (down @ across) * across)
    return np.column_stack((across, down, np.cross(across, down)))


def _smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _top(points, marks, f):
    torso = np.array([f["torso_width"], f["torso_length"], f["torso_width"]])
    result = points * torso
    for i, side in enumerate((-1, 1)):
        shoulder, tip = marks[i], marks[i + 2]
        # Blend toward an independent stretch along the splayed sleeve.
        # Pin the sleeve root to the shoulder after adjusting the torso.
        root = max(side * shoulder[0], side * marks[i + 4, 0])
        span = side * tip[0] - root
        if span < 0.1 * root:
            raise ValueError("sleeve landmarks must extend beyond the torso")
        weight = _smooth((side * points[:, 0] - root) / span)
        axis = _unit(tip - shoulder)
        offset = points - shoulder
        along = (offset @ axis)[:, None] * axis
        sleeve = (shoulder * torso + along * f["sleeve_length"]
                  + (offset - along) * f["sleeve_width"])
        result += weight[:, None] * (sleeve - result)
    return result


def _pants(points, marks, f):
    # Use the intermediate pair (knees or hips) to separate the waist
    # adjustment from the additional taper toward the two leg openings.
    mid = marks[2:4, 1].mean()
    end = marks[4:6, 1].mean()
    if not 0.1 * end < mid < 0.9 * end:
        raise ValueError("expected knee or hip landmarks between waist and hems")
    y = points[:, 1]
    width = f["waist_width"] + _smooth(y / mid) * (f["leg_width"] - f["waist_width"])
    width *= 1 + _smooth((y - mid) / (end - mid)) * (f["taper"] - 1)
    result = points.copy()
    result[:, (0, 2)] *= width[:, None]
    result[:, 1] *= f["leg_length"]
    return result


class MeshDistortion(ValueError):
    """The proposed deformation violates a face or edge constraint."""


def _check_faces(points, changed, triangles):
    faces = np.asarray(triangles)
    if (faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0
            or faces.dtype.kind not in "iu" or faces.min() < 0 or faces.max() >= len(points)):
        raise ValueError("expected triangle vertex indices in range")

    def measures(p):
        a, b, c = p[faces].transpose(1, 0, 2)
        return np.cross(b - a, c - a), np.linalg.norm([a - b, b - c, c - a], axis=2)

    n, edge = measures(points)
    m, new_edge = measures(changed)
    # Reject flipped or collapsed faces and excessive local distortion,
    # including where the sleeve and torso stretches meet.
    if np.any(np.sum(n * m, axis=1) <= 0):
        raise MeshDistortion("degenerate or flipped triangle")
    area, new_area = np.linalg.norm(n, axis=1), np.linalg.norm(m, axis=1)
    if (np.any(new_edge < 0.6 * edge) or np.any(new_edge > 1.5 * edge)
            or np.any(new_area < 0.5 * area) or np.any(new_area > 1.8 * area)):
        raise MeshDistortion("excessive local cloth distortion")


def deform_garment(points, check_points, kind, factors, success_distance, triangles=None):
    """Return new local USD points and unscaled Train score thresholds.

    Supply rest points (N x 3), six zero-based check_point indices and
    original success_distance values from the garment JSON. Pass the USD
    triangles (M x 3) when generating a physical mesh. Omitted factors are
    1.0. A taper below 1 narrows the leg openings. Preserve the original
    simulator init_scale since size is already applied to the points.
    """
    return _deform(points, check_points, kind, factors, success_distance, triangles,
                   proportion_limit=0.1)


def _deform(points, check_points, kind, factors, success_distance, triangles, *, proportion_limit):
    """Shared math for the simulator and offline range checks. Keep the live limit fixed."""
    f = dict.fromkeys(factor_names(kind), 1.0)
    for key, value in factors.items():
        limit = 0.1 if key == "size" else proportion_limit
        if (key not in f or isinstance(value, bool)
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not 1 - limit <= value <= 1 + limit):
            raise ValueError(f"invalid {kind} variation factor {key!r}")
        f[key] = float(value)
    p = np.asarray(points, dtype=float)
    ids = np.asarray(check_points)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError("expected finite 3D rest points")
    if (ids.shape != (6,) or ids.dtype.kind not in "iu" or len(set(ids)) != 6
            or ids.min() < 0 or ids.max() >= len(p)):
        raise ValueError("expected six distinct check_point indices in range")
    pairs, upper = _SCORES[kind]
    a, b = np.array(pairs).T
    distances = np.asarray(success_distance, dtype=float)
    if (distances.shape != a.shape or not np.isfinite(distances).all()
            or np.any(distances < 0) or np.any(distances[upper] == 0)):
        raise ValueError("invalid success distances")
    origin = p[ids[:2]].mean(axis=0)
    axes = _frame(p[ids])
    local = (p - origin) @ axes
    marks = local[ids]
    if (np.any(marks[::2, 0] >= 0) or np.any(marks[1::2, 0] <= 0)
            or np.any(marks[4:, 1] <= 0)):
        raise ValueError("inconsistent garment landmark order")
    deform = _top if kind.startswith("top_") else _pants
    delta = (deform(local, marks, f) * f["size"] - local) @ axes.T
    changed = p + (delta - delta.mean(axis=0))
    if not np.isfinite(changed).all():
        raise ValueError("non-finite garment deformation")
    if triangles is not None:
        _check_faces(p, changed, triangles)

    # Preserve each condition's threshold divided by its own rest distance.
    # The simulator multiplies these lengths by init_scale at scoring time.
    def lengths(mesh):
        return np.linalg.norm(mesh[ids[a]] - mesh[ids[b]], axis=1)

    before, after = lengths(p), lengths(changed)
    if np.any(before < 1e-8) or np.any(after < 1e-8):
        raise ValueError("degenerate scoring landmark pair")
    # LeHome's score measures distances in cm while the mesh uses metres.
    # A Train garment should require at least one fold from its rest pose.
    if np.all(before[upper] * 100 <= distances[upper]):
        raise ValueError("garment meets every fold distance at rest")
    return changed, (distances * (after / before)).tolist()
