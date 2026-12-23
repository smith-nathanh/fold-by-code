"""Measure simulated jaw pressure, hold, escape and release at the station timestep."""
import argparse
import csv
from pathlib import Path

import numpy as np

from .fixtures import Setting, pad_rig


def compression(c, layers):
    """Zero-gravity stepped closure. Average the final 10 ms at each stop."""
    rig, move, gap = pad_rig(c, layers)
    previous = gap
    samples = []
    for mm in (.1, .3, .6, 1.2, 2.4, 1.2, .6, .3, .1, 0.):
        opening = gap-mm*.001
        for position in np.linspace(previous, opening, c.hz//50):
            move(position)
        trace = []
        for _ in range(c.hz//50):
            move(opening)
            f = rig.force()
            trace.append((f[1, 1]-f[0, 1])*.5)
        last = trace[-c.hz//100:]
        samples.append(dict(closure_mm=mm, gap_mm=opening*1000, normal_N=float(np.mean(last)),
                            std_N=float(np.std(last))))
        previous = opening
    loads = np.array([r["normal_N"] for r in samples])
    return dict(**rig.timing(), curve=samples,
                passed=bool(np.all(np.diff(loads[:5]) > 0) and abs(loads[-1]) < .001))


def configurations():
    # Include the unmodified area law as a control for the 5 N and pressure probes.
    for mesh in (20, 10):
        for backend in ("nedo-area", "nedo-pad", "nedo-thin"):
            yield Setting(backend, 32, 2000, mesh)


def study(root, workers, shell=False):
    from .suite import run
    for n in (1, 2, 4):
        measurements = [("compression", dict(layers=n)), ("pinch", dict(layers=n, target_N=5.)),
                        ("pull", dict(layers=n, target_N=.08, pull=True))]
        if shell:
            configs = [Setting("nedo-shell", 32, 2000, mesh) for mesh in (20, 10)]
            run(root/f"shell-{n}", configs, workers, measurements)
        else:
            run(root/f"layers-{n}", list(configurations()), workers, measurements)
    if shell:
        return
    check = [Setting("nedo-pad", 64, 2000, mesh) for mesh in (20, 10)]
    run(root/"effort", check, workers, [("pinch", dict(layers=1, target_N=5.))])


def doubled(root, workers):
    """Separate iteration sensitivity from load sensitivity on a doubled strip."""
    from .suite import run
    configs = [Setting("nedo-pad", n, 2000, mesh) for n in (32, 64, 128) for mesh in (20, 10)]
    run(root/"doubled", configs, workers, [("pinch", dict(layers=2, target_N=1.))])
    run(root/"doubled-high", configs[2:], workers, [("pinch", dict(layers=2, target_N=5.))])


def report(root, output):
    from .report import read_suite
    output.mkdir(parents=True, exist_ok=True)
    rows, curves = [], []
    for name in ("layers-1", "layers-2", "layers-4", "effort", "shell-1", "shell-2", "shell-4", "doubled", "doubled-high"):
        for item in read_suite(root/name):
            result = item["result"].copy()
            settings = dict(**item["setting"], layers=item["args"]["layers"], test=item["test"])
            for step, entry in enumerate(result.pop("curve", [])):
                curves.append(dict(settings, step=step, **entry))
            rows.append({**settings, **item["args"], **result})
    for name, entries in (("curves", curves), ("probes", rows)):
        with (output/f"{name}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in entries for k in row)),
                               lineterminator="\n")
            w.writeheader()
            w.writerows(entries)
    print(len(rows), "measurements,", len(curves), "pressure samples")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--doubled", action="store_true")
    p.add_argument("--shell", action="store_true")
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if args.report:
        report(args.root, args.report)
    elif args.doubled:
        doubled(args.root, args.workers)
    else:
        study(args.root, args.workers, args.shell)
