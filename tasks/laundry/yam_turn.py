"""Try rotating a panel into the two-arm folding workspace under pad friction."""
import argparse
import numpy as np

from .yam_cloth import execute
from .yam_spread import towel
from .yam_square import tow


def flat():
    r, f, _ = towel()
    return r, f, r+[.01, -.08, .007]


def turn(z=.016, radius=.172, target=1.46):
    def frame(t, theta, h):
        hands = []
        for s in (-1, 1):
            x = .01+s*radius*np.cos(theta)
            y = -.08+s*radius*np.sin(theta)
            yaw = np.arctan2(s*.35-x, y+.30)+np.pi/2-theta
            hands.append([x, y, h, .055, np.clip(yaw, -2.07, 2.07)])
        return t, hands
    angles = np.linspace(0., target, 6)
    return [frame(0., 0., .12),frame(.7, 0., z)] + [
        frame(.7+.52*k, a, z) for k,a in enumerate(angles[1:],1)] + [frame(4., angles[-1], .109)]


def turn_fold(z=.016, target=1.67):
    path = turn(z, target=target)
    for t, pair in tow()[4:]:
        if 5.3 <= t <= 6.6:
            for hand in pair:
                hand[1] += .026
        path.append((t+1.8, pair))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("--press", type=float, default=.016)
    parser.add_argument("--angle", type=float, default=1.46)
    parser.add_argument("--fold", action="store_true")
    args = parser.parse_args()
    plan = turn_fold if args.fold else turn
    data = execute(plan(args.press, target=args.angle), [flat()], 8)
    np.savez(args.output, **data)
