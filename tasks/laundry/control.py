"""Observation and action interface for the two-shirt extraction task."""
from dataclasses import dataclass

import numpy as np

from .scene import FINGER

DECISION_S = .60


@dataclass(frozen=True)
class Observation:
    rgb: np.ndarray
    depth: np.ndarray
    jaw_centers: np.ndarray
    jaw_forces: np.ndarray


@dataclass(frozen=True)
class Pick:
    """One Cartesian pinch in metres, with a fixed vertical approach."""
    x: float
    y: float
    tip_z: float
    gap: float
    release_z: float = .23
    gather: float = 0.
    force: float = 0.


def motion(pick, station, initial_jaws, time):
    """Translate a bounded pick into smooth jaw motion from the observation onward."""
    if not isinstance(pick, Pick):
        raise TypeError("expected a Pick")
    if not (abs(pick.x) <= .12 and abs(pick.y) <= .155
            and .02 <= pick.tip_z <= .075 and .010 <= pick.gap <= .06
            and .16 <= pick.release_z <= .32 and 0 <= pick.gather <= .045
            and 0 <= pick.force <= 25):
        raise ValueError("pick outside the basket, aperture or height limits")
    # Edges of the open fingers stay clear of the inner rim throughout approach.
    first = initial_jaws.mean(axis=0)
    start = [*first[:2], first[2]-FINGER[2],
             initial_jaws[1, 0]-initial_jaws[0, 0]-2*FINGER[0]]
    keys = np.array([
        (DECISION_S, *start),
        (.74, pick.x, pick.y, pick.tip_z, .12),
        (.98, pick.x, pick.y, pick.tip_z, pick.gap),
        (1.60, pick.x, pick.y, .46, pick.gap),
        (1.82, pick.x, pick.y, .46, pick.gap),
        (2.60, station.landing, 0., .46, pick.gap),
        (2.98, station.landing, 0., pick.release_z, pick.gap),
        (3.12, station.landing, 0., pick.release_z, .12),
        (3.48, station.landing, 0., .41, .12),
        (3.90, station.landing, 0., .41, .12),
    ])
    idx = np.clip(np.searchsorted(keys[:, 0], time), 1, len(keys)-1)
    a, b = keys[idx-1], keys[idx]
    u = np.clip((time-a[:, 0]) / (b[:, 0]-a[:, 0]), 0., 1.)
    _, x, y, z, aperture = (a + (b-a)*(u*u*(3-2*u))[:, None]).T
    spread = FINGER[0] + aperture/2
    # Begin lifting during the second half of closure. Blend back into
    # the ordinary raised pose without changing the carry trajectory.
    rise = np.clip((time-.85)/.16, 0., 1.)
    blend = np.clip((time-.98)/.62, 0., 1.)
    z += pick.gather * (rise*rise*(3-2*rise)) * (1-blend*blend*(3-2*blend))
    return np.stack([np.column_stack([x+s*spread, y, z+FINGER[2]]) for s in (-1, 1)], axis=1).astype(np.float32)


def regulate(pick, time, nominal, previous, forces, hz):
    """Move the aperture toward a desired pinch load using only the last reading."""
    measured = (forces[1, 0] - forces[0, 0]) / 2
    previous_gap = previous[1, 0] - previous[0, 0] - 2*FINGER[0]
    minimum = nominal[1, 0] - nominal[0, 0] - 2*FINGER[0]
    if time <= 2.98:
        velocity = np.clip(.065 * (measured - pick.force), -.60, .15)
        gap = max(minimum, min(.07, previous_gap + velocity/hz))
    else:
        # Release from the gap actually reached, without closing back to the limit.
        gap = max(minimum, min(.12, previous_gap + .75/hz))
    result = nominal.copy()
    result[:, 0] = nominal[:, 0].mean() + np.array([-1., 1.])*(FINGER[0]+gap/2)
    return result
