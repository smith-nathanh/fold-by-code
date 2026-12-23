"""Drop two loose shirts, observe them, then execute a depth-guided grasp."""
import argparse
import numpy as np

from .scene import garments
from .yam import PARK
from .yam_cloth import Episode
from .yam_policy import transfer, edge_transfer


def settle(seed, iterations, **physics):
    start = [[-.32, .03, .27, .095, 0.], [*PARK, .095, 0.]]
    load = [(r, f, x+np.array([-.62, -.15, .01], np.float32))
            for r, f, x in garments(seed, drop=True)]
    episode = Episode(start, load, iterations, **physics)
    episode.move(.6, start)
    return episode


def run(seed, iterations, policy=transfer):
    episode = settle(seed, iterations)
    view = episode.observe()
    actions = policy(view)
    print("proposed pick", actions[1][1][0], flush=True)
    for duration, command in actions:
        episode.move(duration, command)
    return dict(episode.recording(), seed=seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("--seed", default=100, type=int)
    parser.add_argument("--iterations", default=32, type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--edge", action="store_true")
    mode.add_argument("--squeeze", action="store_true")
    mode.add_argument("--raised", action="store_true")
    mode.add_argument("--shallow", action="store_true")
    args = parser.parse_args()
    from functools import partial
    policy = (partial(edge_transfer, squeeze=args.squeeze or args.raised, release=.16 if args.raised else .08)
              if args.edge or args.squeeze or args.raised
              else partial(transfer, shallow=args.shallow))
    np.savez(args.output, **run(args.seed, args.iterations, policy), shallow=args.shallow, edge=args.edge or args.squeeze or args.raised,
             squeeze=args.squeeze or args.raised, raised=args.raised)
