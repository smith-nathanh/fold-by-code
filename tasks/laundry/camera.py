"""Orthographic RGB-D camera centered over the basket, looking down the Z axis.

Pixel [row, col] samples the world ray (X[col], Y[row], CAMERA_Z - depth).
Distances are in metres. Colors are unlit cloth and fixture materials. The
opaque backing below the basket sits at z = -0.02 m.
"""
import numpy as np


CAMERA_Z = .8
X = (np.arange(240) - 119.5) * .002
Y = (109.5 - np.arange(220)) * .002
X.flags.writeable = Y.flags.writeable = False
_CLOTH = np.array([(39, 113, 183), (235, 111, 49), (53, 151, 93)], np.uint8)


def _cloth(z, rgb, xyz, faces, offsets, x, y):
    """Rasterize both sides at pixel centers using a shared depth buffer."""
    if not faces.size:
        return
    triangles = xyz[faces]
    low = triangles[:, :, :2].min(axis=1)
    high = triangles[:, :, :2].max(axis=1)
    left = x.searchsorted(low[:, 0])
    right = x.searchsorted(high[:, 0], side="right")
    top = (-y).searchsorted(-high[:, 1])
    bottom = (-y).searchsorted(-low[:, 1], side="right")
    a, b, c = triangles.transpose(1, 0, 2)
    u, v = b - a, c - a
    det = u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0]

    # Only evaluate pixels in each projected bounding box. Skip an edge-on
    # triangle rather than dividing by a zero projected area.
    width = right - left
    counts = width * (bottom - top)
    counts[det == 0] = 0
    face = np.repeat(np.arange(len(faces)), counts)
    local = np.arange(len(face)) - (counts.cumsum() - counts)[face]
    row, col = np.divmod(local, width[face])
    row += top[face]
    col += left[face]
    dx, dy = x[col] - a[face, 0], y[row] - a[face, 1]
    s = (dx*v[face, 1] - dy*v[face, 0]) / det[face]
    t = (dy*u[face, 0] - dx*u[face, 1]) / det[face]
    inside = (s >= -1e-12) & (t >= -1e-12) & (s+t <= 1+1e-12)
    height = a[face, 2] + s*u[face, 2] + t*v[face, 2]
    inside &= height <= CAMERA_Z
    face = face[inside]
    pixel = row[inside]*len(x) + col[inside]
    height = height[inside]
    np.maximum.at(z.ravel(), pixel, height)
    visible = height == z.ravel()[pixel]
    fabric = np.searchsorted(offsets[1:], faces[face[visible], 0], side="right")
    rgb.reshape(-1, 3)[pixel[visible]] = _CLOTH[fabric % len(_CLOTH)]


def observe(xyz, triangles, offsets, boxes, jaws, finger_half, *, x=X, y=Y):
    """Return visible RGB (uint8) and axial depth (float32) for one frame.

    The default sensor covers the basket. Supply world-space column and row
    centers in metres to cover another area such as the work surface.
    """
    x, y = np.asarray(x), np.asarray(y)
    if (x.ndim != 1 or y.ndim != 1 or not x.size or not y.size
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or not (np.diff(x) > 0).all() or not (np.diff(y) < 0).all()):
        raise ValueError("pixel grids need increasing x and decreasing y")
    xyz = np.asarray(xyz, dtype=np.float64)
    rgb = np.full((len(y), len(x), 3), (238, 240, 242), dtype=np.uint8)
    z = np.full(rgb.shape[:2], -.02)
    _cloth(z, rgb, xyz, np.asarray(triangles), np.asarray(offsets), x, y)

    def box(center, half, color):
        cx, cy, height = center
        hx, hy, hz = half
        if height + hz > CAMERA_Z:
            return
        cols = slice(x.searchsorted(cx-hx), x.searchsorted(cx+hx, side="right"))
        rows = slice((-y).searchsorted(-cy-hy), (-y).searchsorted(-cy+hy, side="right"))
        patch = z[rows, cols]
        visible = height + hz >= patch
        patch[visible] = height + hz
        rgb[rows, cols][visible] = color

    for shape in boxes:
        box(shape[:3], shape[3:], (196, 207, 219))
    for center in jaws:
        box(center, finger_half, (61, 80, 99))
    return rgb, (CAMERA_Z - z).astype(np.float32)
