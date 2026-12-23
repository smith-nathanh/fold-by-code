"""Test a 24 cm square fold that will fit the output bay."""
import argparse
import numpy as np

from .yam_cloth import execute
from .yam_fold import alignment
from .yam_spread import towel

CENTER = -.097


def lengthwise():
    rest, faces, xyz = towel()
    xyz[:, :2] = np.column_stack((-(xyz[:, 1]+.08), xyz[:, 0]+CENTER))
    return rest, faces, xyz


def hand(side, x, y, z, gap, along_y):
    yaw = np.arctan2(side*.35-x, y+.30) - (side*np.pi/2 if along_y else 0.)
    return [x, y, z, gap, yaw]


def square():
    def spread(t, r, z):
        return t, [hand(-1, -.04, CENTER-r, z, .095, False),
                   hand(1, .062, CENTER+r, z, .095, False)]

    def fold(t, y, z, gap):
        return t, [hand(s, s*.108, y, z, gap, True) for s in (-1, 1)]

    return [spread(0., .146, .10), spread(.7, .146, .0165),
            spread(1.7, .232, .0165), spread(2.2, .232, .074),
            spread(3., .12, .16), fold(4.6, -.247, .16, .066),
            fold(5.3, -.32, .085, .066), fold(5.9, -.32, .016, .066),
            fold(6.6, -.32, .016, .005), fold(7.5, -.265, .128, .005),
            fold(8.5, -.125, .195, .005), fold(9.6, .038, .115, .005),
            fold(10.4, .095, .039, .005), fold(11., .095, .039, .07),
            fold(11.6, .095, .13, .07)]


def deliver(z=.021, wide=False):
    path = square()
    def frame(dt, x, y, h):
        right = hand(1, x, y, h, .095, False)
        if wide:
            right[4] -= .90
        return path[-1][0]+dt, [[-.35, .01, .24, .095, 0.], right]

    x = .083 if wide else 0.
    return path + [frame(1.4, x, .015, .125), frame(2., x, .015, z),
                   frame(6., .62+x, -.15, z), frame(6.6, .62+x, -.15, .15)]


def tow(z=.016, goal_y=-.19, turn=0.):
    """Pinch the doubled crease and pull toward the output area."""
    path = square()

    def frame(dt, x, y, h, g):
        right = hand(1, x, y, h, g, False)
        right[4] = min(right[4]+1.18, 2.05) + (turn if dt >= 7.8 else 0.)
        return path[-1][0]+dt, [[-.35, .01, .24, .095, 0.], right]

    return path + [frame(1.8, .077, -.095, .12, .061),
                   frame(2.5, .077, -.095, z, .061),
                   frame(3.2, .077, -.095, z, .003),
                   frame(3.8, .077, -.095, .049, .002),
                   frame(7.8, .735, goal_y, .049, .002),
                   frame(8.5, .735, goal_y, .036, .069),
                   frame(9.1, .735, goal_y, .14, .069)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--deliver", action="store_true")
    parser.add_argument("--press", type=float)
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("--tow", action="store_true")
    parser.add_argument("--goal-y", type=float, default=-.19)
    parser.add_argument("--turn", type=float, default=0.)
    args = parser.parse_args()
    if args.tow and (args.deliver or args.wide):
        parser.error("choose one delivery method")
    if args.tow:
        path = tow(.016 if args.press is None else args.press, args.goal_y, args.turn)
    elif args.deliver:
        path = deliver(.021 if args.press is None else args.press, args.wide)
    else:
        path = square()
    data = execute(path, [lengthwise()], args.iterations)
    np.savez(args.output, **data)
    print(np.ptp(data["xyz"][-1], axis=0), alignment(data["xyz"][-1], square=True))
