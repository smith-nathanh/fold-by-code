"""Check for excessive strain during the common drop without running a policy."""
import argparse
import csv

import numpy as np

from .experiment import HZ, SETTLE_ITERATIONS, SETTLE_STEPS, simulate
from .scene import Station, garments, jaws
from .score import strain


def check(seed, *, settle_iterations=SETTLE_ITERATIONS):
    station = Station()
    time = np.arange(SETTLE_STEPS+1)/HZ
    trajectory = np.stack([jaws(t, station, drop=True) for t in time])
    data = simulate("nedo", station, garments(seed, drop=True), trajectory,
                    settle_iterations=settle_iterations)
    stats = strain(data["xyz"], data["rest"], data["triangles"])
    return dict(seed=seed, settle_iterations=settle_iterations, **stats,
                within_limits=stats["peak_p99_abs_strain"] <= .15 and stats["peak_edge_ratio"] <= 2.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--settle-iterations", type=int, default=SETTLE_ITERATIONS)
    parser.add_argument("--csv", required=True)
    args = parser.parse_args()
    with open(args.csv, "x", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=("seed", "settle_iterations", "peak_edge_ratio", "peak_p99_abs_strain",
                                                   "within_limits"), lineterminator="\n")
        writer.writeheader()
        for seed in args.seeds:
            result = check(seed, settle_iterations=args.settle_iterations)
            writer.writerow(result)
            output.flush()
            print(result)


if __name__ == "__main__":
    main()
