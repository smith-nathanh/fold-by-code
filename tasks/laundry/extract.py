"""Run the CPU basket task, keeping raw evaluation data out of demonstrations."""
import argparse
from dataclasses import fields
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import depth
from .control import Pick
from .demos import export_demo
from .experiment import HZ, ITERATIONS, SETTLE_ITERATIONS, SETTLE_STEPS, trial
from .score import score

SPLITS = {"practice": range(5), "train": range(5, 15), "test": range(100, 120)}
CONTROLLERS = {"depth": depth.choose, "fixed": None}


def snapshot():
    """Track the local task and policy source including uncommitted changes."""
    files = ("camera", "control", "depth", "experiment", "scene", "score", "intersections", "demos", "extract")
    return {name: hashlib.sha256(Path(__file__).with_name(name+".py").read_bytes()).hexdigest()
            for name in files}


def run(root, split, policy, seed, *, settle_iterations=SETTLE_ITERATIONS):
    if seed not in SPLITS[split]:
        raise ValueError(f"seed {seed} is outside {split}")
    choose = CONTROLLERS[policy]
    out = root / split / policy
    out.mkdir(parents=True, exist_ok=True)
    label = f"nedo-drop-{seed}"
    result = out / (label+".json")
    capture = out / (label+".npz")
    if result.exists() or capture.exists():
        raise FileExistsError(f"existing trial {out / label}, use a different --out")
    report = dict(solver="nedo", case="drop", controller=policy, split=split, seed=seed,
                  device="cpu", hz=HZ, iterations=ITERATIONS, sources=snapshot(),
                  settle_steps=SETTLE_STEPS, settle_iterations=settle_iterations,
                  versions={p: version(p) for p in ("newton", "newton-neural", "warp-lang", "numpy", "torch")})
    print(f"Running {split}/{policy}/{seed} on CPU", flush=True)
    start = perf_counter()
    try:
        data = trial("nedo", seed, "drop", controller=choose, settle_iterations=settle_iterations)
    except (FloatingPointError, RuntimeError) as exc:
        report.update(error=str(exc), clean_transfer=False, controlled_transfer=False)
    else:
        report["simulation_s"] = round(perf_counter() - start, 2)
        data.update(controller=policy, split=split)
        if "pick" in data:
            report["pick"] = {f.name: float(v) for f, v in zip(fields(Pick), data["pick"], strict=True)}
        np.savez_compressed(capture, **data)
        report.update(score(data))
        if split == "train" and report["clean_transfer"]:
            demo = Path("demos") / f"{policy}-{seed}.npz"
            export_demo(data, report, root / demo)
            report["demo"] = str(demo)
    result.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(f"{policy} {seed} clean={report['clean_transfer']} {report.get('error', '')}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", choices=(*CONTROLLERS, "both"), default="depth")
    parser.add_argument("--split", choices=SPLITS, default="practice")
    parser.add_argument("--seeds", nargs="+", type=int, help="defaults to the full selected split")
    parser.add_argument("--settle-iterations", type=int, default=SETTLE_ITERATIONS,
                        help="iterations per physics step through 0.60 s (4 reproduces the original benchmark)")
    parser.add_argument("--out", type=Path, default=Path("results/extraction"))
    args = parser.parse_args()
    seeds = args.seeds or SPLITS[args.split]
    if len(set(seeds)) != len(seeds) or any(s not in SPLITS[args.split] for s in seeds):
        parser.error("choose unique seeds within the selected split")
    names = ("fixed", "depth") if args.controller == "both" else (args.controller,)
    errors = []
    for seed in seeds:
        for policy in names:
            report = run(args.out, args.split, policy, seed, settle_iterations=args.settle_iterations)
            if "error" in report:
                errors.append(report["error"])
    if errors:
        raise SystemExit(errors)


if __name__ == "__main__":
    main()
