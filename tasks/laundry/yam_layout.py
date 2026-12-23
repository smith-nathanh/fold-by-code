"""Continuous prepared-shirt extraction and first two-hand layout attempt."""
import argparse
import numpy as np

from .yam_cloth import schedule, shirts, execute


def layout(second_pass=False):
    path = schedule(2, True)
    for _, hands in path[5:]:
        hands[0][0:2] = [0., -.11]
        hands[0][4] = np.arctan2(-.35, .19)

    def sweep(t, x, y, z, gap):
        return t, [[s*x, y, z, gap, np.arctan2(s*(.35-x), y+.30)] for s in (-1, 1)]

    # Move the first arm aside before bringing the other into the shared space.
    if second_pass:
        return path + [(9.4, [[-.20, -.055, .18, .095, -.55], path[-1][1][1]]),
                       sweep(10.8, .097, -.035, .15, .095), sweep(11.6, .097, -.035, .021, .095),
                       sweep(12.5, .19, -.035, .021, .095), sweep(13., .19, -.035, .125, .095),
                       sweep(14., .106, -.165, .125, .095), sweep(14.7, .106, -.165, .022, .095),
                       sweep(15.5, .16, -.17, .022, .095), sweep(16.1, .16, -.17, .15, .095)]
    return path + [(9.4, [[-.20, -.055, .18, .095, -.55], path[-1][1][1]]),
                   sweep(10.8, .108, -.045, .15, .09), sweep(11.6, .108, -.045, .023, .09),
                   sweep(12.4, .175, -.045, .023, .09), sweep(13., .175, -.045, .15, .09)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("--iterations", type=int, default=32)
    parser.add_argument("--second-pass", action="store_true")
    args = parser.parse_args()
    np.savez(args.output, **execute(layout(args.second_pass), shirts(2), args.iterations))
