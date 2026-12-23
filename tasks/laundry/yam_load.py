"""Three-item development load with separate T-shirt, shorts and towel meshes."""
import argparse
import numpy as np

from .scene import _relax_seams, shirt, shorts
from .yam_spread import towel
from .yam_cloth import Episode
from .yam import PARK


def mixed(seed):
    rng = np.random.default_rng(seed)
    patterns = [shirt(), shorts(), towel()[:2]]
    bottom = .155
    for k, (rest, faces) in enumerate(patterns):
        # Bend strips without compressing their rest lengths. The towel needs
        # deeper pleats to fit within the basket's mouth.
        width = rng.integers(2, 4)
        angle = rng.uniform(.97, 1.04) if k == 2 else rng.uniform(.60, .76)
        col = np.rint((rest[:, 0]-rest[:, 0].min())/.02).astype(int)
        slope = 1-2*(((np.arange(col.max())+rng.integers(2*width))//width) % 2)
        xyz = rest.copy()
        xyz[:, 0] *= np.cos(angle)
        xyz[:, 2] += .02*np.sin(angle)*np.r_[0, np.cumsum(slope)][col]
        _relax_seams(xyz, rest, faces)
        yaw = rng.uniform(-.22, .22)
        c, s = np.cos(yaw), np.sin(yaw)
        xyz[:, :2] = xyz[:, :2] @ [[c, s], [-s, c]]
        xyz[:, :2] += [-.62, -.15] + rng.uniform(-.006, .006, 2)
        xyz[:, 2] += bottom-xyz[:, 2].min()
        bottom = xyz[:, 2].max()+.055
        yield rest, faces, xyz


def load(seed):
    start = [[-.32, .03, .27, .095, 0.], [*PARK, .095, 0.]]
    station = Episode(start, mixed(seed), iterations=8)
    station.move(.8, start)
    return station


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    episode = load(args.seed)
    np.savez(args.output, **episode.recording(), seed=args.seed)
