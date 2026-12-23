"""Diagnostic convergence test from the beginning of a recorded free hold."""
import argparse
import json
import numpy as np

from .scene import garments
from .yam_cloth import Episode
from .yam_score import balance


def probe(data, iterations):
    start, stop = 2600, 2750
    if (len(data["offsets"]) != 3 or len(data["time"]) != 5300
            or not np.allclose(data["command"][start:stop], data["command"][start-1])):
        raise ValueError("expected a stationary two-shirt hold at 5.2–5.5 s")
    prefix = {key: data[key][:start] for key in Episode.fields}
    for key in ("rest", "faces", "offsets"):
        prefix[key] = data[key]
    prefix["initial"] = np.vstack([p+np.array([-.62, -.15, .01], np.float32)
                                   for _, _, p in garments(int(data["seed"]), drop=True)])
    prefix["iterations"] = iterations
    episode = Episode.resume(prefix, allow_legacy=True)
    episode.move(.3, episode.command)
    trace = episode.recording()
    indices = np.arange(start+50, stop)
    split = prefix["offsets"][1]
    if (trace["xyz"][indices, split:, 2].min() < .14 or
            trace["xyz"][indices, :split, 2].max() > .12 or
            np.any(trace["rigid_contacts"][indices])):
        raise ValueError("invalid free hold")
    return dict(iterations=iterations, source_iterations=int(data["iterations"]),
                max_delta_from_source_mm=float(1000*np.max(np.abs(
                    trace["xyz"][start:stop]-data["xyz"][start:stop]))),
                **balance(trace, indices, split))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("capture")
    parser.add_argument("--iterations", type=int, required=True)
    args = parser.parse_args()
    with np.load(args.capture) as data:
        print(json.dumps(probe(data, args.iterations), indent=2))
