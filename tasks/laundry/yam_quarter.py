"""Bring both short ends of the half-folded towel toward its middle."""
import argparse
import numpy as np

from .yam_cloth import execute
from .yam_fold import program
from .yam_spread import towel


def tuck(path, sign, depth=.0175, end=.01):
    t = path[-1][0]

    def frame(dt, x, z, gap):
        y = -.062
        hand = [sign*x, y, z, gap, np.arctan2(sign*(.35-x), y+.30)]
        park = [-sign*.35, .01, .24, .095, 0.]
        return t+dt, [hand, park] if sign < 0 else [park, hand]

    return path + [frame(1.2, .217, .11, .067), frame(1.9, .217, depth, .067),
                   frame(2.6, .217, depth, .005), frame(3.2, .19, .082, .005),
                   frame(3.8, .13, .106, .005), frame(4.4, end+.03, .071, .005),
                   frame(4.9, end, .04, .005), frame(5.5, end, .04, .078),
                   frame(6.2, end, .20, .078)]


def compact():
    first = tuck(program(), -1)
    first.append((first[-1][0]+1.4, [[-.35, .01, .24, .095, 0.], [.35, .01, .24, .095, 0.]]))
    return tuck(first, 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("--iterations", type=int, default=32)
    args = parser.parse_args()
    data = execute(compact(), [towel()], args.iterations)
    np.savez(args.output, **data)
    print(np.ptp(data["xyz"][-1], axis=0))
