"""Offline checks for strict cloth crossings at recorded simulation frames."""
import numpy as np


def _mesh(xyz, triangles):
    xyz = np.asarray(xyz, dtype=np.float64)
    faces = np.asarray(triangles)
    if xyz.ndim != 3 or xyz.shape[2] != 3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("expected finite (T, N, 3) positions and at least one frame")
    if (faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or faces.dtype.kind not in "iu"
            or faces.min() < 0 or faces.max() >= xyz.shape[1]):
        raise ValueError("expected nonempty (F, 3) triangle indices within vertex range")
    return xyz, faces


def _candidates(points, edges, faces):
    """Sweep along the widest axis, then test all three bounding intervals."""
    a, b = points[edges.T]
    p, q, r = points[faces.T]
    lower = np.minimum(p, np.minimum(q, r))
    upper = np.maximum(p, np.maximum(q, r))
    axis = np.ptp(points, axis=0).argmax()
    order = lower[:, axis].argsort()
    starts = lower[order, axis]
    # Every overlapping face must start within one maximum face width
    # to the left of the edge, or somewhere along the edge's span.
    width = (upper[:, axis] - lower[:, axis]).max()
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    first = starts.searchsorted(lo[:, axis] - width)
    last = starts.searchsorted(hi[:, axis], side="right")
    counts = last - first
    i = np.repeat(np.arange(len(edges)), counts)
    # Flatten the variable-length ranges [first[i], last[i]) without a loop.
    row_starts = counts.cumsum() - counts
    j = order[first[i] + np.arange(len(i)) - row_starts[i]]
    for dim in range(3):
        overlap = (lo[i, dim] <= upper[j, dim]) & (hi[i, dim] >= lower[j, dim])
        i, j = i[overlap], j[overlap]
    incident = (edges[i, :, None] == faces[j, None, :]).any(axis=(1, 2))
    return i[~incident], j[~incident]


def _crossings(points, edges, faces, eps=1e-6):
    """Return edge and face IDs. Leave a one-micrometre margin for contact."""
    i, j = _candidates(points, edges, faces)
    a, b = points[edges[i].T]
    p, q, r = points[faces[j].T]
    normal = np.cross(q - p, r - p)
    margin = eps * np.linalg.norm(normal, axis=1)
    da = np.einsum("ij,ij->i", a - p, normal)
    db = np.einsum("ij,ij->i", b - p, normal)
    # Require opposite sides of the face plane. Zero-area faces cannot pass.
    cut = ((da > margin) & (db < -margin)) | ((db > margin) & (da < -margin))
    t = da[cut] / (da[cut] - db[cut])
    hit = a[cut] + t[:, None] * (b[cut] - a[cut])
    # Signed in-plane distance to each side, scaled by normal and side lengths.
    inside = np.ones(len(hit), dtype=bool)
    for start, end in ((p, q), (q, r), (r, p)):
        side = end[cut] - start[cut]
        area = np.cross(side, hit - start[cut])
        inside &= np.einsum("ij,ij->i", normal[cut], area) > margin[cut] * np.linalg.norm(side, axis=1)
    return i[cut][inside], j[cut][inside]


def diagnostics(xyz, triangles, offsets):
    """Count unique edge–face penetrations per frame, within and between garments.

    xyz contains (frame, vertex, XYZ) positions in metres. Offsets partition the
    vertex array and include its final length. First frame indices are zero-based
    or None. This checks sampled surfaces only. It cannot detect coplanar overlap,
    touching, insufficient cloth thickness, or crossings between recorded frames.
    """
    xyz, faces = _mesh(xyz, triangles)
    bounds = np.asarray(offsets)
    if (bounds.ndim != 1 or len(bounds) < 2 or bounds.dtype.kind not in "iu"
            or bounds[0] != 0 or bounds[-1] != xyz.shape[1] or np.any(bounds[1:] <= bounds[:-1])):
        raise ValueError("offsets must partition all vertices into nonempty garments")
    garment = np.searchsorted(bounds[1:], np.arange(xyz.shape[1]), side="right")
    if np.any(garment[faces] != garment[faces[:, :1]]):
        raise ValueError("a triangle spans multiple garments")
    sides = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.unique(np.sort(sides, axis=1), axis=0)
    counts = {"inter": [], "self": []}
    for points in xyz:
        i, j = _crossings(points, edges, faces)
        same = garment[edges[i, 0]] == garment[faces[j, 0]]
        count = np.count_nonzero(same)
        counts["self"].append(count)
        counts["inter"].append(len(i) - count)
    result = {}
    for kind, series in counts.items():
        frames = np.flatnonzero(series)
        result[kind + "_crossing_frames"] = len(frames)
        result[kind + "_max_crossings"] = int(max(series))
        result[kind + "_first_crossing_frame"] = int(frames[0]) if len(frames) else None
    return result


def _shrink_limit(tri, half):
    """Largest uniform inward box shrink that still touches each centered triangle."""
    a, b, c = tri.transpose(1, 0, 2)
    # Separating axes: three box normals, triangle normal, nine edge cross products.
    axes = list(np.eye(3))
    axes.append(np.cross(b - a, c - a))
    axes.extend(np.cross(edge, basis) for edge in (b - a, c - b, a - c) for basis in np.eye(3))
    depth = np.full(len(tri), half.min())
    for axis in axes:
        # Projection radius drops by d * ||axis||_1 when all half-extents
        # shrink by d. Each nonzero axis gives one upper bound on d.
        projection = (tri * axis.reshape(-1, 1, 3)).sum(axis=2)
        radius = (half * np.abs(axis)).sum(axis=-1)
        margin = radius - np.maximum(projection.min(axis=1), -projection.max(axis=1))
        scale = np.abs(axis).sum(axis=-1)
        limit = np.divide(margin, scale, out=np.full_like(depth, np.inf), where=scale > 0)
        depth = np.minimum(depth, limit)
    return depth


def box_intrusion(xyz, triangles, centers, half):
    """Maximum sampled depth in metres inside an axis-aligned box, zero for no intrusion.

    Centers are (T, B, 3) with one set per mesh frame. Half-extents are (B, 3)
    or a shared (3,). Depth is the distance to the nearest box wall at the
    deepest point on any triangle, including points between mesh vertices.
    """
    xyz, faces = _mesh(xyz, triangles)
    centers = np.asarray(centers, dtype=np.float64)
    half = np.asarray(half, dtype=np.float64)
    if (centers.ndim != 3 or centers.shape[0] != len(xyz) or centers.shape[2] != 3
            or not np.isfinite(centers).all()):
        raise ValueError("expected finite (T, B, 3) box centers matching the mesh frames")
    if half.shape not in ((3,), centers.shape[1:]) or not np.isfinite(half).all() or np.any(half <= 0):
        raise ValueError("expected positive (B, 3) or (3,) half-extents")
    half = np.broadcast_to(half, centers.shape[1:])
    best = 0.
    for points, boxes in zip(xyz, centers):
        p, q, r = points[faces.T]
        lo = np.minimum(p, np.minimum(q, r))
        hi = np.maximum(p, np.maximum(q, r))
        # Only triangles overlapping the box shrunk by the current best can improve it.
        for center, size in zip(boxes, half):
            if size.min() <= best:
                continue
            mask = ((lo < center + size - best) & (hi > center - size + best)).all(axis=1)
            if mask.any():
                tri = points[faces[mask]] - center
                depth = _shrink_limit(tri, size)
                best = max(best, float(depth.max()))
    return best
