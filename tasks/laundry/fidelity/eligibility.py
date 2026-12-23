"""Independent review of exact captures. Unknown or historic scores never self-certify."""
import json
from pathlib import Path

REVIEW = Path(__file__).resolve().parents[3]/"experiments/yam-fidelity/review.json"


def qualified(report):
    if (report.get("split") != "practice" or report.get("success") is not True
            or report.get("controlled") is not True or report.get("geometry_ok") is not True
            or "error" in report or not REVIEW.is_file()):
        return False
    review = json.loads(REVIEW.read_text())
    key = report.get("trajectory_sha256", "")
    record = review["captures"].get(key)
    if not record or len(key) != 64:
        return False
    return (all(k in report and k in record and record[k] == report[k] for k in
                ("benchmark", "seed", "policy_sha256", "index"))
            and all(record.get(gate) is True for gate in
                    ("contact_ok", "force_ok", "convergence_ok", "replay_ok")))


def current_status(report):
    """Re-evaluate a historical sample flag without mutating its original score."""
    if report.get("candidate") or report.get("demo"):
        return dict(report, demo=qualified(report), candidate=True)
    return report
