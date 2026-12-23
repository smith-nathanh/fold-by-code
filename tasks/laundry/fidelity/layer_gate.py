"""Independent checks for the optional inter-panel model before station replay."""
import argparse
import csv
import json
from pathlib import Path

from .report import read_suite


def required():
    for mm in (10, 20):
        for n in (32, 64, 128):
            for shift in (0, 3):
                yield mm, n, "sheet-compression", (("offset_mm", shift),)
            for ratio in (.5, .9, 1.1, 1.5):
                yield mm, n, "sheet-slide", (("ratio", ratio),)
        for iterations in (64, 128):
            for layers, load in ((2, 1.), (2, 5.), (4, 5.)):
                yield mm, iterations, "pinch", (("layers", layers), ("target_N", load))


def evaluate(rows):
    evidence = {}
    for row in rows:
        s = row["setting"]
        if (s["backend"] != "nedo-layers" or s["hz"] != 2000 or s["density"] != .2
                or s["epsilon"] != .01 or s["radius"] != .005):
            raise ValueError("foreign physics setting")
        k = (s["mesh_mm"], s["iterations"], row["test"], tuple(sorted(row["args"].items())))
        if k in evidence:
            raise ValueError("duplicate evidence")
        result = row["result"]
        ok = result.get("passed") is True and "error" not in result
        if row["test"] == "pinch":
            ok = (ok and all(result.get(x) is True for x in ("hold", "force_ok", "load_ok", "released"))
                  and result["residual_fraction"] < .05 and result["normal_rms_fraction"] < .1
                  and len(result["slip_mm"]) == row["args"]["layers"]
                  and max(map(abs, result["slip_mm"])) < 2.)
        evidence[k] = ok
    tests = list(required())
    failed = [k for k in tests if not evidence.get(k)]
    return dict(required=len(tests), passed=len(tests)-len(failed), failed=failed, ready=not failed)


def check(root):
    rows = [row for name in ("sheets", "sheets-refined", "2", "4", "2-light")
            for row in read_suite(root/("nedo-layers-"+name))]
    return evaluate(rows)


def report(root, output):
    verdict = check(root)
    records, samples = [], []
    for folder in sorted(root.iterdir()):
        if not (folder/"schedule.json").is_file():
            continue
        for row in read_suite(folder):
            config = {**row["setting"], "test":row["test"], **row["args"]}
            values = row["result"].copy()
            for sample in values.pop("values", []):
                samples.append({**config, **sample})
            records.append({**config, **values})
    output.mkdir(exist_ok=True, parents=True)
    for name, data in (("checks", records), ("pressure", samples)):
        with (output/f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in data for k in r)),
                                    lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    (output/"gate.json").write_text(json.dumps(verdict, indent=2)+"\n")
    print(verdict)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    report(args.root, args.output)
