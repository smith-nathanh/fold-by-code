"""Simulator-side checks on settled Train cloth, before the first action."""
import numpy as np


_TABLE_Z = .521  # Measured in metres from the pinned scene's overhead depth.


def placement_error(world_points):
    """Return a log-safe reason or None for an N×3 mesh in world metres.

    The pinned LeHome scene has a fixed table and overhead camera. The guard
    checks for usable cloth near the table, allowing lifted cuffs and sleeves
    outside the frame. It says nothing about how easy the fold will be.
    """
    try:
        points = np.asarray(world_points)
    except (TypeError, ValueError):
        return "invalid_mesh"
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 3
            or points.dtype.kind not in "fiu"):
        return "invalid_mesh"
    if not np.isfinite(points).all():
        return "nonfinite_mesh"

    # Intersect the 640×480 camera's corner rays with the table plane.
    # Horizontal half-width shrinks from .457 m at y=-.358
    # to .323 m at y=.261, about the optical centre x=-.015.
    x, y, z = points.T
    visible = (y >= -.358) & (y <= .261) & (np.abs(x + .015) <= .380 - .216 * y)
    if np.count_nonzero(visible) <= len(points) / 2:
        return "outside_workspace"

    # Allow 10 mm of contact tolerance and 20 mm for cloth thickness and
    # wrinkles. In the 14 usable smoke-test starts, 83–98% of the particles
    # were in this band. Require a majority in *both* the band and footprint.
    supported = visible & (z >= _TABLE_Z - .010) & (z <= _TABLE_Z + .020)
    if np.count_nonzero(supported) <= len(points) / 2:
        return "not_on_table"
    # Reject a point or sliver. The smallest supported span in the same
    # captures was 228 mm, well above this conservative 50 mm floor.
    if np.any(np.ptp(points[supported, :2], axis=0) < .05):
        return "collapsed_mesh"
    return None
