"""Compare numerical fidelity and cost on independent, controller-free fixtures."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import json
import multiprocessing
from pathlib import Path

from .backend import BACKENDS
from .pads import compression
from . import sheets
from .fixtures import Setting, slide, pinch, elastic, hinge


def settings(backend):
    base = Setting(backend, 32)
    yield replace(base, iterations=8)
    yield base
    yield replace(base, mesh_mm=10)
    yield replace(base, hz=2000, iterations=8)
    yield replace(base, iterations=64)
    yield replace(base, iterations=128)
    yield replace(base, density=.40)
    yield replace(base, epsilon=.0001)
    yield replace(base, radius=.0025)


def cases(full=True):
    yield from (("slide", {"ratio": k}) for k in (.5, .9, 1.1, 1.5))
    for layers in (1, 2, 4):
        yield "pinch", dict(layers=layers)
    if full:
        for compression in (.1, .6):
            yield "pinch", dict(compression_mm=compression)
        for layers in (1, 2, 4):
            yield "pull", dict(layers=layers, pull=True)
        for mode in ("stretch", "bend"):
            for scale in (1., 4.):
                yield mode, dict(mode=mode, scale=scale)


def measure(c, kind, args):
    fn = {"sheet-compression": sheets.compression, "sheet-slide": sheets.slide,
          "compression": compression, "slide": slide, "pinch": pinch, "pull": pinch,
          "stretch": elastic, "bend": elastic, "hinge": hinge}[kind]
    try:
        result = fn(c, **args)
    except (RuntimeError, FloatingPointError, ValueError) as exc:
        result = dict(passed=False, error=f"{type(exc).__name__}: {exc}")
    return dict(setting=asdict(c), test=kind, args=args, result=result)


def run(folder, configurations, workers, probes):
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(c, name, args) for c in configurations for name, args in probes]
    schedule = [dict(setting=asdict(c), test=name, args=args) for c, name, args in jobs]
    path = folder/"schedule.json"
    if path.exists() and json.loads(path.read_text()) != schedule:
        raise ValueError("use a fresh directory for a different schedule")
    if not path.exists():
        path.write_text(json.dumps(schedule, indent=2)+"\n")
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = {}
        for i, job in enumerate(jobs):
            dst = folder/f"{i:04d}.json"
            if not dst.exists():
                pending[pool.submit(measure, *job)] = dst
        for future in as_completed(pending):
            dst = pending[future]
            row = future.result()
            tmp = dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, allow_nan=False)+"\n")
            tmp.replace(dst)
            print(dst.stem, row["test"], row["result"].get("error", row["result"]["passed"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plate", action="store_true")
    mode.add_argument("--ramp", action="store_true")
    mode.add_argument("--hinge", action="store_true")
    mode.add_argument("--fine-load", action="store_true")
    mode.add_argument("--squeeze", action="store_true")
    mode.add_argument("--servo", action="store_true")
    mode.add_argument("--matrix", action="store_true")
    parser.add_argument("--contact-only", action="store_true")
    parser.add_argument("--backend", choices=[*BACKENDS, "both"], default="both")
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--hz", type=int, default=500)
    parser.add_argument("--mesh-mm", type=int, default=20)
    parser.add_argument("--epsilon", type=float, default=.01)
    args = parser.parse_args()
    names = ["vbd", "nedo"] if args.backend == "both" else [args.backend]
    configs = ([c for pair in zip(*(settings(name) for name in names)) for c in pair]
               if args.matrix else [Setting(name, args.iterations, args.hz, args.mesh_mm, args.epsilon)
                                    for name in names])
    probes = list(cases(not args.contact_only))
    if args.plate:
        probes = [("slide", dict(ratio=r)) for r in (.5, .9, 1.1, 1.5)]
    elif args.fine_load:
        probes = [("pinch", dict(layers=1, target_N=5.))]
        configs = [Setting("nedo-area", n, hz=hz, mesh_mm=10)
                   for hz in (500, 1000, 2000) for n in (32, 64)]
    elif args.squeeze:
        probes = [("pinch", dict(layers=1, target_N=load)) for load in (.08, 1., 5.)]
        configs = [Setting(name, n, hz=args.hz) for name in ("vbd", "nedo", "nedo-anchored", "nedo-area")
                   for n in (8, 32, 64)]
    elif args.servo:
        probes = [("pinch", dict(layers=n, target_N=.08)) for n in (1, 2, 4)]
    elif args.hinge:
        probes = [("hinge", {})]
        configs = [Setting(name, n, mesh_mm=mm) for name in ("vbd", "nedo")
                   for n in (8, 32, 64, 128) for mm in (20, 10)]
    elif args.ramp:
        probes = [("slide", dict(ratio=r, ramp=True)) for r in (.5, .9)]
        configs = [Setting(name, n) for name in BACKENDS if name in ("vbd", "nedo", "nedo-quadratic", "nedo-anchored") for n in (8, 32)]
        configs.extend([Setting("nedo", 64, epsilon=.0001), Setting("nedo-anchored", 64),
                        Setting("nedo", 32, mesh_mm=10), Setting("nedo-anchored", 32, mesh_mm=10)])
        if args.backend != "both":
            configs = [Setting(args.backend, 32, mesh_mm=mm) for mm in (10, 20)]
    run(args.output, configs, args.workers, probes)
