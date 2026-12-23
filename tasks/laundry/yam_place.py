"""Try sliding a folded panel onto the right side without breaking the episode."""
import argparse
import numpy as np

from .yam_cloth import execute
from .yam_fold import alignment, program
from .yam_spread import towel


def place(path, y=-.035, z=.021):
    t = path[-1][0]
    def frame(dt, x, h):
        left = [-.35, .01, .24, .095, 0.]
        right = [x, y, h, .095, np.arctan2(.35-x, y+.30)]
        return t+dt, [left, right]

    return path + [frame(1.4, .11, .125), frame(2., .11, z),
                   frame(5.4, .64, z), frame(6., .64, .15)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("--iterations", type=int, default=32)
    parser.add_argument("--press", type=float, default=.021)
    args = parser.parse_args()
    data = execute(place(program(), z=args.press), [towel()], args.iterations)
    np.savez(args.output, **data)
    for i in (3849, -1):
        print(alignment(data["xyz"][i]), data["xyz"][i].mean(axis=0))
