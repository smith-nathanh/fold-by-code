"""Independent feasibility fixtures for the two sewn patterns."""
import argparse
import numpy as np

from .scene import shirt, shorts
from .yam_cloth import Episode
from .yam_footprint import material_metrics
from .yam_square import hand


def laid_out(kind):
    rest, faces = {"shirt": shirt, "shorts": shorts}[kind]()
    points = rest.copy()
    points[:, :2] = np.column_stack((-rest[:, 1], rest[:, 0]-.105))
    points[:, 2] += .014
    return rest, faces, points


def panel_fold(kind, height=.016, gentle=False, narrow=False):
    """Rotate one half over the centreline. Grip the sleeve and body separately."""
    radii = (.145, .087) if kind == "shirt" else (.106, .106)
    reach = (.100, .104) if kind == "shirt" else (.103, .103)
    if gentle:
        reach = (.107, .108) if kind == "shirt" else (.108, .108)
    if narrow:
        reach = (.107, .108) if kind == "shirt" else (.106, .106)
        radii = (.158, .099) if kind == "shirt" else (.118, .118)
    def frame(t, span, z, g):
        if narrow:
            if g == .07:
                g = .044
            elif g == .004:
                g = .011
                if t >= 3.6:
                    z += .012
            if t >= 4.:
                span = .80
        if gentle and g == .004:
            g = .010
            if t >= 3.6:
                z += .015
        return t, [hand(s, s*x, -.105+span*r, z, g, True)
                   for s, x, r in zip((-1, 1), reach, radii)]
    return [frame(0., -1., .12, .07), frame(.8, -1., height, .07),
            frame(1.5, -1., height, .004), frame(2.2, -.72, .084, .004),
            frame(2.9, .05, .106, .004), frame(3.6, .81, .058, .004),
            frame(4., .91, .046, .004), frame(4.6, .91, .046, .075),
            frame(5.3, .91, .16, .075)]


def single_fold(kind, height):
    """Test whether the middle of one sewn edge can carry both corners."""
    r = .094 if kind == "shirt" else .112
    def frame(t, span, z, g):
        return t, [hand(-1, -.016, -.105+span*r, z, g, True),
                   [.35, .01, .24, .095, 0.]]
    return [frame(0., -1., .12, .062), frame(.8, -1., height, .062),
            frame(1.5, -1., height, .007), frame(2.2, -.74, .084, .007),
            frame(2.9, .03, .115, .007), frame(3.6, .80, .083, .007),
            frame(4., .9, .056, .007), frame(4.6, .9, .056, .075),
            frame(5.3, .9, .14, .075)]


def trial(kind, height, iterations, gentle=False, narrow=False, single=False):
    path = single_fold(kind, height) if single else panel_fold(kind, height, gentle, narrow)
    episode = Episode(path[0][1], [laid_out(kind)], iterations)
    for (start, _), (end, target) in zip(path, path[1:]):
        episode.move(end-start, target)
    data = episode.recording()
    print(material_metrics(data["xyz"][-1], data["rest"], data["faces"]))
    return dict(data, pattern=kind)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("pattern", choices=("shirt", "shorts"))
    parser.add_argument("--height", type=float, default=.016)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--gentle", action="store_true")
    parser.add_argument("--narrow", action="store_true")
    parser.add_argument("--single", action="store_true")
    args = parser.parse_args()
    np.savez(args.output, **trial(args.pattern, args.height, args.iterations, args.gentle, args.narrow, args.single))
