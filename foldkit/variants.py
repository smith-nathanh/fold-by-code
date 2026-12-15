"""Offline recognition probes from recorded Train starts.

Split by geometry before generating variants. A synthetic observation inherits
its source category and IDs. It cannot establish that a fold would work.
"""
from dataclasses import dataclass
import math
import random

import numpy as np

from .scene import Scene, decode_depth


def _cloud(xyz):
    points = np.asarray(xyz, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("expected a nonempty array of finite XYZ points in metres")
    center = (points[:, :2].min(axis=0) + points[:, :2].max(axis=0)) / 2
    return points, center


@dataclass(frozen=True)
class Transform:
    """Scale about the world XY bounding box center, rotate around +Z, then translate.

    The effective X and Y factors are scale * scale_x and scale * scale_y.
    Height, point order and point count stay fixed. All lengths are in metres.
    """
    scale: float = 1.0
    scale_x: float = 1.0
    scale_y: float = 1.0
    angle_deg: float = 0.0
    dx_m: float = 0.0
    dy_m: float = 0.0

    def __post_init__(self):
        scales = (self.scale, self.scale_x, self.scale_y)
        if not all(math.isfinite(x) for x in (*scales, self.angle_deg, self.dx_m, self.dy_m)):
            raise ValueError("transform parameters must be finite")
        if min(scales) <= 0:
            raise ValueError("scale factors must be positive")

    def apply(self, xyz):
        """Return a transformed copy of an Nx3 foreground cloud."""
        return self._apply(*_cloud(xyz))

    def _apply(self, points, center):
        out = points.copy()
        theta = math.radians(self.angle_deg)
        c, s = math.cos(theta), math.sin(theta)
        if self.angle_deg or self.scale != 1 or self.scale_x != 1 or self.scale_y != 1:
            factors = self.scale * np.array([self.scale_x, self.scale_y])
            matrix = np.array([[c, -s], [s, c]]) * factors
            out[:, :2] = (points[:, :2] - center) @ matrix.T + center
        out[:, :2] += [self.dx_m, self.dy_m]
        return out


def sample_transforms(count, *, seed=0, scale=.05, axis=.05, angle_deg=5., shift_m=.01):
    """Draw a reusable tuple of transforms with independent uniform perturbations.

    Ranges are half-widths around identity. Set axis=0 for uniform scale or
    scale=0 for independent X and Y scaling alone. Rotation is in degrees.
    """
    if type(count) is not int or count < 1 or type(seed) is not int:
        raise ValueError("use a positive integer count and an integer seed")
    if not (0 <= scale < 1 and 0 <= axis < 1):
        raise ValueError("scale and axis ranges must be in [0, 1)")
    if not all(math.isfinite(x) and x >= 0 for x in (angle_deg, shift_m)):
        raise ValueError("motion ranges must be finite and nonnegative")
    rng = random.Random(seed)
    return tuple(Transform(scale=1 + rng.uniform(-scale, scale),
                           scale_x=1 + rng.uniform(-axis, axis), scale_y=1 + rng.uniform(-axis, axis),
                           angle_deg=rng.uniform(-angle_deg, angle_deg),
                           dx_m=rng.uniform(-shift_m, shift_m), dy_m=rng.uniform(-shift_m, shift_m))
                 for _ in range(count))


@dataclass(frozen=True, eq=False)
class Variant:
    """Pass only xyz to the predictor. The other fields are for analysis."""
    xyz: np.ndarray
    transform: Transform
    episode_id: str
    garment_id: str
    placement_id: str
    category: str
    geometry_id: str | None = None


def _above_table(xyz, scene):
    """Approximate starting cloth by height above the most common depth plane."""
    if not len(xyz):
        raise ValueError("no valid depth readings")
    z = xyz[:, 2]
    levels, counts = np.unique(np.rint(z * 1000), return_counts=True)
    height = z - levels[counts.argmax()] / 1000
    points = xyz[(height > .003) & (height < .040)]
    for base, _ in scene.base.values():
        points = points[np.linalg.norm(points[:, :2] - base[:2], axis=1) > .09]
    return points


def variants(dataset, transforms, *, stride=2, foreground=None):
    """Yield one Variant per transform per distinct recorded Train placement.

    For each placement use the first episode with frame zero. Decode it once
    and apply the same finite sequence of transforms to every placement.
    foreground(xyz) may select its own Nx3 points from the calibrated depth
    cloud in metres. By default keep points 3–40 mm above the table and
    outside a 90 mm radius around each arm base. An empty crop raises.
    """
    if type(stride) is not int or stride < 1:
        raise ValueError("stride must be a positive integer")
    transforms = tuple(transforms)
    if not transforms or not all(isinstance(t, Transform) for t in transforms):
        raise ValueError("supply one or more Transform objects")
    seen = set()
    for ep in dataset:
        m = ep.meta
        key = m["garment_id"], m["placement_id"]
        if key in seen or 0 not in m["frames"]:
            continue
        seen.add(key)
        scene = Scene(m["scene"])
        xyz, _ = scene.cloud(decode_depth(ep.frame(0)["depth"]), stride)
        points, center = _cloud(_above_table(xyz, scene) if foreground is None else foreground(xyz))
        for t in transforms:
            yield Variant(t._apply(points, center), t, m["id"], *key, m["category"], m.get("geometry_id"))
