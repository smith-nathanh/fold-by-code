"""Two-hand opening tests on a landed mixed-load panel."""
import argparse
import numpy as np

from .yam_workflow import run


def hand(side, x, y, z, gap=.095, along_y=False):
    yaw = np.arctan2(side*.35-x, .30+y)
    if along_y:
        yaw -= side*np.pi/2
    return [x, y, z, gap, yaw]


def pull_apart(view):
    """Grasp at opposite exposed margins and lift to remove slack, then release."""
    def move(dt, a, b, h, g):
        return dt, np.array([hand(-1, *a, h, g, True), hand(1, *b, h, g)])
    left, right = (-.093, -.208), (.0, -.078)
    return [move(1.55, left, right, .155, .061),
            move(.85, left, right, .016, .061),
            move(.65, left, right, .016, .004),
            move(.75, (-.133, -.195), (.059, -.083), .104, .002),
            move(1.3, (-.26, -.165), (.174, -.103), .078, .002),
            move(.6, (-.27, -.165), (.181, -.103), .032, .002),
            move(.6, (-.27, -.165), (.181, -.103), .032, .075),
            move(.65, (-.27, -.165), (.181, -.103), .145, .075)]


def peel(view):
    """Pull one exposed margin while the other hand remains clear."""
    def move(dt, x, h, g):
        return dt, np.array([hand(-1, -.27, -.09, .18), hand(1, x, -.11, h, g)])
    return [move(1.45, .0, .15, .072), move(.8, .0, .022, .072),
            move(.65, .0, .022, .004), move(.8, .072, .156, .002),
            move(1.25, .248, .062, .002), move(.55, .248, .062, .095),
            move(.65, .248, .17, .095)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--peel", action="store_true")
    args = parser.parse_args()
    with np.load(args.source) as source:
        np.savez(args.output, **run(None, (peel if args.peel else pull_apart,), saved=source))
