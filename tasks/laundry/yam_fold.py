"""Continuous towel spread and half-fold experiment on the shared workspace."""
import argparse
import numpy as np

from .yam_spread import sweep_edges, towel
from .yam_cloth import execute


def program(place=-.017):
    def frame(t, y, z, gap):
        return t, [[s*.16, y, z, gap, np.arctan2(s*.19, y+.30)-s*np.pi/2]
                   for s in (-1, 1)]
    return sweep_edges() + [
        frame(3., -.18, .09, .066), frame(3.6, -.18, .016, .066),
        frame(4.2, -.18, .016, .005), frame(4.8, -.15, .065, .005),
        frame(5.4, -.10, .078, .005), frame(6.1, place-.025, .052, .005),
        frame(6.6, place, .036, .005), frame(7.1, place, .036, .07),
        frame(7.7, place, .145, .07)]


def alignment(xyz, *, square=False):
    """Corresponding material points on the two halves should lie above each other."""
    grid = xyz.reshape(13, 25, 3)
    if square:
        grid = grid.transpose(1, 0, 2)
    mid = len(grid)//2
    errors = np.linalg.norm(grid[:mid, :, :2]-grid[:mid:-1, :, :2], axis=-1)
    return dict(mean_mm=float(errors.mean()*1000), p95_mm=float(np.percentile(errors, 95)*1000),
                height_mm=float(np.ptp(grid[:, :, 2])*1000))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("--iterations", type=int, default=32)
    parser.add_argument("--place", type=float, default=-.017)
    args = parser.parse_args()
    data = execute(program(args.place), [towel()], args.iterations)
    np.savez(args.output, **data)
    print(alignment(data["xyz"][-1]))
