"""Fixed practice and held-out starting states. No controller is used for screening."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path


def screen(seed):
    import contextlib
    import os
    import numpy as np
    from ..yam_drop import settle
    from ..yam_audit import location
    from ..score import strain
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        data = settle(seed, 8).recording()
    x, faces = data["xyz"], data["faces"]
    rows = []
    for lo, hi in zip(data["offsets"][:-1], data["offsets"][1:]):
        triangles = faces[(faces[:, 0] >= lo) & (faces[:, 0] < hi)]-lo
        row = strain(x[:, lo:hi], data["rest"][lo:hi], triangles)
        row["contained"] = location(x[-100:, lo:hi]) == "basket"
        rows.append(row)
    valid = bool(np.all(data["peak"] < [96, 128]) and not np.any(data["rigid_contacts"])
                 and all(r["contained"] and r["peak_edge_ratio"] <= 2.5
                         and r["peak_p99_abs_strain"] <= .15 for r in rows))
    return dict(seed=seed, valid=valid, items=rows)


def build(path, workers):
    path.mkdir(parents=True, exist_ok=True)
    manifest = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name, start, count in (("practice", 1000, 100), ("test", 2000, 20)):
            selected = []
            while len(selected) < count:
                group = range(start, start+count-len(selected))
                if group.stop > (2000 if name == "practice" else 3000):
                    raise RuntimeError("candidate range exhausted")
                pending = [s for s in group if not (path/f"{s}.json").exists()]
                for row in pool.map(screen, pending):
                    (path/f"{row['seed']}.json").write_text(json.dumps(row))
                    print(name, row["seed"], row["valid"], flush=True)
                selected.extend(s for s in group if json.loads((path/f"{s}.json").read_text())["valid"])
                start = group.stop
            manifest[name] = selected
    (path/"loads.json").write_text(json.dumps(manifest, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    build(args.output, args.workers)
