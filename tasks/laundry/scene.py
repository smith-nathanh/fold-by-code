"""Metric basket fixture and independently sewn low-resolution T-shirts."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Station:
    # z=0 is the bottom of the basket. Boxes are cx, cy, cz, hx, hy, hz.
    rim: float = .15
    half_x: float = .21
    half_y: float = .19
    table: float = .08
    landing: float = .54

    def boxes(self):
        x, y, z = self.half_x, self.half_y, self.rim / 2
        return np.array([
            (0, 0, -.01, x, y, .01),
            *[(s*(x+.008), 0, z, .008, y+.016, z) for s in (-1, 1)],
            *[(0, s*(y+.008), z, x, .008, z) for s in (-1, 1)],
            (self.landing, 0, self.table-.02, .30, .32, .02),
        ], dtype=np.float32)


def shirt():
    """Two panels with closed shoulders and sides, open neck, hem and cuffs."""
    def opening(p, q):
        return (p[1] == q[1] == -6 or (p[1] == q[1] == 6 and max(abs(p[0]), abs(q[0])) <= 2)
                or abs(p[0]) == abs(q[0]) == 8)

    return _panels(((x, y) for y in range(-6, 6) for x in range(-8, 8)
                    if y >= 2 or -5 <= x < 5), opening)


def shorts():
    """Two panels joined down the sides and inseams. Waist and leg hems stay open."""
    def opening(p, q):
        return p[1] == q[1] and abs(p[1]) == 5

    return _panels(((x, y) for y in range(-5, 5) for x in range(-6, 6)
                    if y >= -1 or x not in (-1, 0)), opening)


def _panels(cells, opening):
    points, faces, boundary = {}, [], {}

    def vertex(i, j, side):
        return points.setdefault((i, j, side), len(points))

    for x, y in cells:
        ring = [(x, y), (x+1, y), (x+1, y+1), (x, y+1)]
        for p, q in zip(ring, ring[1:] + ring[:1]):
            if (q, p) in boundary:
                del boundary[q, p]
            else:
                boundary[p, q] = True
        for side in (-1, 1):
            a, b, c, d = (vertex(*p, side) for p in ring[::side])
            faces.extend([(a, b, c), (a, c, d)])
    for p, q in boundary:
        if opening(p, q):
            continue
        a, b = vertex(*p, -1), vertex(*q, -1)
        c, d = vertex(*q, 1), vertex(*p, 1)
        faces.extend([(a, b, c), (a, c, d)])
    return (np.array(list(points), np.float32) * np.array([.02, .02, .006], np.float32),
            np.array(faces, np.int32))


def _relax_seams(xyz, rest, faces):
    """Remove artificial stretching from bending the two panels around a crease.

    Project each edge toward its sewn length before dropping the garment.
    No constraints from this initialization run during simulation.
    """
    pairs = np.column_stack([faces.ravel(), np.roll(faces, 1, axis=1).ravel()])
    i, j = np.unique(np.sort(pairs, axis=1), axis=0).T
    lengths = np.linalg.norm(rest[i] - rest[j], axis=1)
    degree = np.bincount(np.r_[i, j])[:, None]
    for _ in range(14):
        edge = xyz[i] - xyz[j]
        correction = edge * (1 - lengths / np.linalg.norm(edge, axis=1))[:, None]
        delta = np.zeros_like(xyz)
        np.add.at(delta, i, -correction)
        np.add.at(delta, j, correction)
        xyz += delta / degree


def garments(seed=0, *, ridge=True, drop=False):
    """Flat rest meshes and initial drop poses. Only the vertices are displaced."""
    rng = np.random.default_rng(seed)
    for upper in (False, True):
        rest, faces = shirt()
        xyz = rest.copy()
        if drop:
            # Zigzag strips with independent bend angle, phase, orientation and
            # position. Each straight segment spans 2–4 grid edges. Both shirts
            # start above the rim and vertically separated, then fall freely.
            width = rng.integers(2, 5)
            phase = rng.integers(2*width)
            signs = 1 - 2 * (((np.arange(16) + phase) // width) % 2)
            tilt = signs * rng.uniform(.55, .75)
            x = .02 * np.r_[0, np.cumsum(np.cos(tilt))]
            z = .02 * np.r_[0, np.cumsum(np.sin(tilt))]
            col = np.rint(rest[:, 0] / .02).astype(int) + 8
            xyz[:, 0] = x[col] - x[8]
            xyz[:, 2] += z[col]
            _relax_seams(xyz, rest, faces)
            xyz[:, 2] += (.28 if upper else .16) - xyz[:, 2].min()
        elif upper and ridge:
            # Gather the fabric into a ridge while preserving in-panel lengths.
            x = rest[:, 0]
            inside = np.clip(x, -.06, .06)
            xyz[:, 0] -= .68 * inside
            xyz[:, 2] += np.sqrt(1-.32**2) * (.06 - np.abs(inside))
        if seed or drop:
            angle = rng.uniform(-np.pi, np.pi) if drop else rng.uniform(-.10, .10)
            c, s = np.cos(angle), np.sin(angle)
            xyz[:, :2] = xyz[:, :2] @ [[c, s], [-s, c]] + rng.uniform(-.012, .012, 2)
        if not drop:
            xyz[:, 2] += .043 if upper else .017
        yield rest, faces, xyz


FINGER = np.array([.012, .028, .055], np.float32)
GAP, DEPTH = .028, .036


def jaws(t, station, *, gap=GAP, depth=DEPTH, drop=False):
    """Interpolated jaw centers, driven only by time. No garment constraints."""
    keys = [
        # time, x, tip height, inner aperture
        (0., 0., .44 if drop else .21, .12),
        (.40, 0., .21, .12),
        (.74, 0., depth, .12),
        (.98, 0., depth, gap),
        (1.60, 0., .46, gap),
        (1.82, 0., .46, gap),
        (2.60, station.landing, .46, gap),
        (2.98, station.landing, .18, gap),
        (3.12, station.landing, .18, .12),
        (3.48, station.landing, .41, .12),
        (3.90, station.landing, .41, .12),
    ]
    for a, b in zip(keys, keys[1:]):
        if t <= b[0]:
            break
    u = np.clip((t-a[0]) / (b[0]-a[0]), 0., 1.)
    _, x, z, aperture = np.array(a) + (np.subtract(b, a) * (u*u*(3-2*u)))
    return np.array([(x+s*(FINGER[0]+aperture/2), 0., z+FINGER[2])
                     for s in (-1, 1)], dtype=np.float32)
