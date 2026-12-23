"""Compare two complete frozen runs on exactly the same held-out loads."""
import argparse
import json
from pathlib import Path

from .run import HERE, VERSION, check_row, digest


def read_test(root):
    config = json.loads((root/"config.json").read_text())
    policy = digest((root/"policy.py").read_text())
    if (config["split"] != "test" or config["indices"] != list(range(20))
            or config["policy_sha256"] != policy or config["benchmark"] != VERSION
            or config["loads_sha256"] != digest((HERE/"loads.json").read_text())):
        raise ValueError("expected a complete frozen test schedule")
    rows = []
    for i in config["indices"]:
        row = json.loads((root/f"{i:03d}"/"score.json").read_text())
        check_row(row, "test", i, policy)
        rows.append(row)
    return rows


def paired(baseline, candidate):
    left, right = read_test(baseline), read_test(candidate)
    report = dict(benchmark=VERSION, loads=len(left), baseline=left[0]["policy_sha256"],
                  candidate=right[0]["policy_sha256"])
    for metric in ("separated", "controlled", "success", "error"):
        a, b = ({r["index"] for r in rows if r.get(metric)} for rows in (left, right))
        report[metric] = dict(baseline=len(a), candidate=len(b), both=len(a & b),
                              baseline_only=sorted(a-b), candidate_only=sorted(b-a),
                              neither=len(left)-len(a | b))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(paired(args.baseline, args.candidate), indent=2))
