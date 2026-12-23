"""Reference controller. The only scene-dependent input used is visible depth."""
import numpy as np

from .camera import CAMERA_Z, X, Y
from .control import Pick


def choose(obs):
    """Favor raised strips with space beside them, then regulate the pinch."""
    height = CAMERA_Z - obs.depth
    # Ignore the rim and the two fingers above the basket. Average across
    # a small patch so that a single high pixel cannot choose the grasp.
    height = np.where((height > 0) & (height < .14), height, 0)
    integral = np.pad(height.astype(np.float64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    i, j = np.ix_(np.where(abs(Y) < .155)[0], np.where(abs(X) < .12)[0])

    def patch(offset):
        a, b = i-9, i+10
        c, d = j+offset-4, j+offset+5
        return (integral[b, d]-integral[a, d]-integral[b, c]+integral[a, c]) / ((b-a)*(d-c))

    # The pads close along X. Compare a 38 x 18 mm strip with both
    # neighboring strips 40 mm away. Discount long reaches toward the rim.
    center = patch(0)
    flank = np.maximum(patch(-20), patch(20))
    score = center + .25*(center-flank) - .06*np.hypot(X[j], Y[i])
    row, col = np.unravel_index(score.argmax(), score.shape)
    x, y = X[j[0, col]], Y[i[row, 0]]
    # The gap is a lower limit. Force feedback normally stops closure earlier.
    return Pick(float(x), float(y), tip_z=.032, gap=.012, release_z=.23, gather=.012, force=6.)
