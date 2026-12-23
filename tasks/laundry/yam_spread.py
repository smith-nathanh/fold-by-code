"""Bimanual reach and flattening fixture, independent of basket extraction."""
import argparse
import numpy as np

from .yam_cloth import execute


def towel():
    """48 x 24 cm single panel with two isometric pleats, no continuing constraints."""
    x, y = np.meshgrid(np.arange(-12, 13), np.arange(-6, 7))
    rest = .02*np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    i = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    faces = np.vstack((np.stack([i, i+1, i+26], axis=1),
                       np.stack([i, i+26, i+25], axis=1)))
    xyz = rest.copy()
    u = abs(xyz[:, 0])
    xyz[:, 0] -= np.sign(xyz[:, 0])*.68*np.clip(u-.08, 0., .12)
    xyz[:, 1] -= .08
    xyz[:, 2] = .008+np.sqrt(1-.32**2)*np.maximum(.06-abs(u-.14), 0.)
    return rest.astype(np.float32), faces.astype(np.int32), xyz.astype(np.float32)


def program(close=True):
    def frame(t, x, z, gap):
        return t, [[s*x, -.08, z, gap, np.arctan2(s*(.35-x), .22)] for s in (-1, 1)]
    grip = .007 if close else .085
    return [frame(0., .1, .11, .085), frame(.6, .10, .019, .085),
            frame(1.3, .10, .019, grip), frame(1.9, .109, .087, grip),
            frame(2.6, .133, .045, grip), frame(3., .133, .019, grip),
            frame(3.6, .133, .019, .085), frame(4.2, .133, .13, .085)]


def sweep_edges(span=.234):
    """Place both open pads on each outer single layer and slide apart."""
    def frame(t, x, z):
        return t, [[s*x, -.08, z, .095, np.arctan2(s*(.35-x), .22)-s*np.pi/2]
                   for s in (-1, 1)]
    return [frame(0., .146, .11), frame(.65, .146, .0165),
            frame(1.65, span, .0165), frame(2.2, span, .10)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("--iterations", type=int, default=32)
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--span", type=float, default=.234)
    args = parser.parse_args()
    np.savez(args.output, **execute(sweep_edges(args.span) if args.sweep else program(not args.open), [towel()], args.iterations))
