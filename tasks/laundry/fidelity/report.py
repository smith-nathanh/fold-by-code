"""Validate sweep completeness and summarize physical diagnostics without policy feedback."""
import argparse
import csv
from dataclasses import fields, replace
import json
from pathlib import Path

from .fixtures import Setting


def read_suite(folder):
    jobs = json.loads((folder/"schedule.json").read_text())
    if not jobs:
        raise ValueError("empty suite")
    for i, job in enumerate(jobs):
        row = json.loads((folder/f"{i:04d}.json").read_text())
        if any(row[k] != v for k, v in job.items()):
            raise ValueError(f"mismatched measurement in {folder} at {i}")
        yield row


def compact(row):
    s, args, r = row["setting"], row["args"], row["result"]
    values = dict(s, test=row["test"], **args)
    if row["test"] == "pinch" and "target_N" not in args:
        values.setdefault("layers", 1)
        values.setdefault("compression_mm", .3)
    values.update(r)
    if "slip_mm" in r:
        values["slip_mm"] = " ".join(f"{x:.7g}" for x in r["slip_mm"])
    if row["test"] == "stretch" and "error" not in r:
        # Small-strain plane stress estimate for a freely contracting uniform strip.
        # The clamped root and the transient response prevent exact equality.
        mu, lam = 80.*args["scale"], 100.
        young = 4*mu*(mu+lam)/(2*mu+lam)
        estimate = 1000*s["density"]*5*9.81*.1**2/(2*young)
        values.update(axial_estimate_mm=estimate,
                      axial_fractional_error=abs(r["mean_mm"]/estimate-1.))
    return values


def summarize(rows):
    """Conservative screen on the standard geometry. Probes alone never certify a demo."""
    slides = {r["ratio"]:r for r in rows if r["test"] == "slide" and not r.get("ramp")}
    grips = {r["layers"]:r for r in rows if r["test"] == "pinch" and r.get("compression_mm") == .3}
    stretch = [r for r in rows if r["test"] == "stretch"]
    complete = (set(slides) == {.5, .9, 1.1, 1.5} and set(grips) == {1, 2, 4})
    if sum(r["test"] == "slide" and not r.get("ramp") for r in rows) != len(slides):
        raise ValueError("duplicate slide probe")
    if sum(r["test"] == "pinch" and r.get("compression_mm") == .3 for r in rows) != len(grips):
        raise ValueError("duplicate pinch probe")
    valid = complete and not any("error" in r for r in rows)
    metrics = dict(complete=complete, valid=valid)
    if not valid:
        return metrics
    metrics.update(
        friction_ok=all(r["passed"] and abs(r["load_ratio"]-1.) < .05 for r in slides.values()),
        hold_ok=all(r["hold"] and r["force_ok"] and r["released"] for r in grips.values()),
        axial_ok=(all(r["axial_fractional_error"] < .15 for r in stretch) if len(stretch) == 2 else None),
        # Elapsed cost per simulated second includes the diagnostic measurements.
        cost=sum(r["wall_s"] for r in rows)/sum(r["sim_s"] for r in rows),
    )
    return metrics


def outcome(r):
    return (r["passed"], r.get("hold"), r.get("released"), r.get("force_ok"),
            r.get("load_ok"), abs(r.get("load_ratio", 1)-1.) < .05)


def sensitivity(records):
    """Compare matched physical probes under one change in resolution or effort."""
    by_setting = {}
    for r in records:
        c = Setting(**{f.name:r[f.name] for f in fields(Setting)})
        key = (r["protocol"], r.get("ratio"), r.get("layers"),
               r.get("compression_mm"), r.get("target_N"), r.get("scale"))
        group = by_setting.setdefault(c, {})
        if key in group:
            raise ValueError(f"repeated measurement {c} {key}")
        group[key] = r
    for c, base in by_setting.items():
        for field, value in (("mesh_mm", c.mesh_mm//2), ("iterations", 2*c.iterations),
                             ("hz", 2*c.hz)):
            if (field == "mesh_mm" and value < 10) or (field == "hz" and value > 2000):
                continue
            other = by_setting.get(replace(c, **{field:value}), {})
            for name in ("slide", "ramp", "pinch", "servo", "squeeze", "hinge"):
                pairs = [(a, other[k]) for k, a in base.items() if k in other and a["protocol"] == name]
                if pairs:
                    yield dict(**vars(c), change=field, new_value=value, test=name, pairs=len(pairs),
                               agree=sum(outcome(a) == outcome(b) for a, b in pairs),
                               both_pass=sum(a["passed"] and b["passed"] and outcome(a)[-1]
                                             and outcome(b)[-1] for a, b in pairs))


def collect(inputs, output):
    groups = {}
    records = []
    for folder in inputs:
        entries = list(read_suite(folder))
        plate_only = all(e["test"] == "slide" for e in entries)
        squeeze = any(e["args"].get("target_N", 0) > .2 for e in entries)
        for entry in entries:
            s = Setting(**entry["setting"])
            data = compact(entry)
            protocol = "squeeze" if squeeze else "servo" if "target_N" in data else (
                "ramp" if data.get("ramp") else data["test"])
            records.append(dict(run=folder.name, protocol=protocol, **data))
            if not plate_only and data["test"] != "hinge" and "target_N" not in data:
                groups.setdefault((folder.name, s), []).append(data)
    output.mkdir(parents=True, exist_ok=True)
    summary = [dict(run=name, **vars(c), **summarize(rows)) for (name, c), rows in groups.items()]
    comparisons = list(sensitivity(records))
    for filename, rows in (("fixtures.csv", records), ("configurations.csv", summary),
                           ("sensitivity.csv", comparisons)):
        with (output/filename).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
                                    lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(f"{len(records)} checks, {len(summary)} configurations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    collect(args.folders, args.output)
