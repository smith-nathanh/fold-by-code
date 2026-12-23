"""Exploration only. Branch from the last raised pose of an existing high carry."""
import argparse
import numpy as np

from .yam_cloth import Episode
from .yam_workflow import draw_down


def branch(source, finish):
    if list(source["stages"]) != ["settle", "high_transfer"]:
        raise ValueError("requires a high-transfer recording")
    k = 4425
    saved = {key: source[key][:k] for key in Episode.fields}
    saved.update({key: source[key] for key in ("initial", "rest", "faces", "iterations", "offsets")})
    if not np.allclose(saved["command"][-1, 0, :3], [0., -.11, .32]):
        raise ValueError("expected raised pose")
    live = Episode.resume(saved, allow_legacy=True)
    for dt, target in draw_down(live.observe(), finish=finish):
        live.move(dt, target)
    return dict(live.recording(), seed=source["seed"], legacy_branch=True, finish=finish,
                stages=["settle", "drape"], stage_ends=[400, len(live.frames)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--finish", type=float, default=-.212)
    args = parser.parse_args()
    with np.load(args.source) as source:
        np.savez(args.output, **branch(source, args.finish))
