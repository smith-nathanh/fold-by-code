"""Offline area and panel correspondence metrics for the mixed load."""

import numpy as np
from PIL import Image, ImageDraw


def footprint(points, faces, pitch=.0005):
    """Projected union area in square metres. Overlapping faces count once."""
    xy = points[:, :2]
    pixels = np.rint((xy-xy.min(axis=0))/pitch).astype(int)
    width, height = pixels.max(axis=0)+1
    if max(width, height) > 8192:
        raise ValueError("mesh exceeds scoring grid")
    image = Image.new("1", (int(width), int(height)))
    draw = ImageDraw.Draw(image)
    for tri in pixels[faces]:
        draw.polygon(tri.ravel().tolist(), fill=1)
    return np.count_nonzero(image)*pitch**2


def mirrored_pairs(rest):
    """Pair symmetric left and right material points, including both shirt panels."""
    ids = {tuple(p): i for i, p in enumerate(rest)}
    if len(ids) != len(rest):
        raise ValueError("duplicate rest coordinates")
    left = np.flatnonzero(rest[:, 0] < 0)
    right = [ids.get((-x, y, z)) for x, y, z in rest[left]]
    if None in right or not len(left) or len(left) != sum(rest[:, 0] > 0):
        raise ValueError("expected symmetric rest pattern")
    return left, np.asarray(right)


def material_metrics(points, rest, faces):
    """Measure both layout and half-fold quality. A heap can have low pair error."""
    left, right = mirrored_pairs(rest)
    distances = np.linalg.norm(points[left, :2]-points[right, :2], axis=1)
    area = footprint(points, faces)
    return dict(footprint_cm2=area*1.e4, area_fraction=area/footprint(rest, faces),
                half_fold_mean_mm=float(distances.mean()*1000),
                half_fold_p95_mm=float(np.percentile(distances, 95)*1000))


def bay_surfaces(points, faces, pitch=.002):
    """Lowest and highest material at each sampled vertical ray in the output bay."""
    w, h = int(round(.36/pitch)), int(round(.40/pitch))
    lower = np.full((h, w), np.inf)
    upper = np.full((h, w), -np.inf)
    p = points.astype(float)
    p[:, :2] = (p[:, :2]-[.44, -.35])/pitch-.5
    for tri in p[faces]:
        a, b, c = tri
        u, v = b-a, c-a
        det = u[0]*v[1]-u[1]*v[0]
        if abs(det) < 1.e-9:
            continue
        x0, y0 = np.maximum(0, np.ceil(tri[:, :2].min(axis=0)).astype(int))
        x1, y1 = np.minimum([w, h], np.floor(tri[:, :2].max(axis=0)).astype(int)+1)
        if x1 <= x0 or y1 <= y0:
            continue
        dy = np.arange(y0, y1)[:, None]-a[1]
        dx = np.arange(x0, x1)-a[0]
        s = (dx*v[1]-dy*v[0])/det
        t = (dy*u[0]-dx*u[1])/det
        valid = (s >= -1.e-7) & (t >= -1.e-7) & (s+t <= 1.0000001)
        z = a[2]+s*u[2]+t*v[2]
        lo, hi = lower[y0:y1, x0:x1], upper[y0:y1, x0:x1]
        np.minimum(lo, z, out=lo, where=valid)
        np.maximum(hi, z, out=hi, where=valid)
    return lower, upper


def stack_profile(layers):
    """Bottom to top. Report projected support, height gaps and interleaving."""
    result = []
    beneath = None
    for name, points, faces in layers:
        lower, upper = bay_surfaces(points, faces)
        mask = np.isfinite(lower)
        count = int(mask.sum())
        if count == 0 or (abs(points[:, :2]-[.62, -.15]) > [.18, .20]).any():
            raise ValueError("whole layer must be in the output bay")
        if beneath is None:
            beneath = np.zeros_like(lower)
        overlap = mask & np.isfinite(beneath)
        gaps = lower[overlap]-beneath[overlap]
        result.append(dict(item=name, overlap_fraction=float(len(gaps)/count),
                           near_fraction=float(np.count_nonzero((gaps >= 0) & (gaps <= .008))/count),
                           inverted_fraction=float(np.count_nonzero(gaps < -.001)/count),
                           min_gap_mm=float(1000*gaps.min()) if len(gaps) else None))
        beneath = upper
    return result
