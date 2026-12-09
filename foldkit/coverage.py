"""Summarize finished Train trials from the bridge and inherited practice logs."""
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field

from .revisions import resolve_policy_revision, revision_control_digest


@dataclass
class _Placement:
    indices: set = field(default_factory=set)
    outcomes: Counter = field(default_factory=Counter)
    incomplete: Counter = field(default_factory=Counter)

    def record(self, index, outcome, partial=False):
        self.indices.add(index)
        counts = self.incomplete if partial else self.outcomes
        counts[outcome] += 1


def _episodes(work, live):
    # A finalized ledger and a still-running bridge can contain the same episode.
    rows = {}

    def collect(records, source):
        for row in records:
            if row.get("episode") is None:
                continue
            session = row.get("session_id") or source
            rows[session, str(row["episode"])] = row

    for path in sorted((work / "logs").glob("session-*/episodes.tsv")):
        with path.open(newline="", encoding="utf-8") as stream:
            collect(csv.DictReader(stream, delimiter="\t"), path.parent.name)
    collect(live, "current")
    return rows


def _placements(rows, commit, digest):
    pinned, same_python, legacy = (defaultdict(_Placement) for _ in range(3))
    for (session, _), row in rows.items():
        category = row.get("category")
        try:
            garment = int(row["garment_index"])
        except (KeyError, TypeError, ValueError):
            continue
        if not category or not row.get("reason"):
            continue
        # The same index in another session could denote a different garment.
        identity = row.get("garment_id") or f"{session}/index-{garment}"
        kind = row.get("run_kind")
        if kind == "partial" and row.get("steps") in (None, "", 0, "0"):
            continue
        if kind in ("policy", "partial") and row.get("control_digest") == digest and row.get("placement_id"):
            key = (category, identity, row["placement_id"])
            same_python[key].record(garment, row["reason"], partial=kind == "partial")
            if row.get("revision") == commit:
                pinned[key].record(garment, row["reason"], partial=kind == "partial")
        elif not kind and row.get("code") == digest[:10]:
            # Old ledgers identify only the last submitting code. They have
            # neither immutable garment IDs nor cross-session placement IDs.
            demo = row.get("demo")
            if demo not in (None, ""):
                place = f"legacy-demo-{demo}"
            elif row.get("start_index") not in (None, ""):
                place = f"{session}/start-{row['start_index']}"
            else:
                continue
            legacy[category, identity, place].record(garment, row["reason"])
    return {"pinned": pinned, "same_python": same_python, "legacy_last_submit": legacy}


def _categories(placements):
    groups = defaultdict(list)
    for (category, garment, _), placement in placements.items():
        groups[category].append((garment, placement))
    out = {}
    for category, entries in sorted(groups.items()):
        totals = Counter()
        incomplete = Counter()
        indices = set()
        for _, placement in entries:
            totals.update(placement.outcomes)
            incomplete.update(placement.incomplete)
            indices.update(placement.indices)
        attempts = sum(totals.values()) + sum(incomplete.values())
        out[category] = {
            "garment_count": len({garment for garment, _ in entries}),
            "garment_indices": sorted(indices),
            "placements": len(entries), "attempts": attempts,
            "repeat_attempts": attempts - len(entries), "outcomes": dict(totals),
            "incomplete": dict(incomplete),
        }
    return out


def _overlap(baseline, candidate):
    def describe(keys):
        entries = []
        for key in sorted(keys):
            category, garment, place = key
            old = baseline.get(key, _Placement())
            new = candidate.get(key, _Placement())
            entries.append({"category": category, "garment_id": garment, "placement_id": place,
                            "garment_indices": sorted(old.indices | new.indices),
                            "baseline_outcomes": dict(old.outcomes), "candidate_outcomes": dict(new.outcomes),
                            "baseline_incomplete": dict(old.incomplete), "candidate_incomplete": dict(new.incomplete)})
        return entries

    return {"matched": describe(baseline.keys() & candidate.keys()),
            "baseline_only": describe(baseline.keys() - candidate.keys()),
            "candidate_only": describe(candidate.keys() - baseline.keys())}


def policy_coverage(work, live, revision, candidate=None):
    rows = _episodes(work, live)
    refs = {"baseline": revision}
    if candidate is not None:
        refs["candidate"] = candidate
    views = {}
    report = {}
    for role, ref in refs.items():
        commit = resolve_policy_revision(work, ref)
        digest = revision_control_digest(work, commit)
        views[role] = _placements(rows, commit, digest)
        report[role] = {"revision": commit, "control_digest": digest,
                        **{name: _categories(counts) for name, counts in views[role].items()}}
    if candidate is not None:
        changed = report["baseline"]["control_digest"] != report["candidate"]["control_digest"]
        report["control_code_changed"] = changed
        # Identical Python cannot distinguish the two commits in content-only
        # records; only an actual pinned run can distinguish their outcomes.
        report["placements"] = {
            name: _overlap(counts, views["candidate"][name])
            for name, counts in views["baseline"].items() if changed or name == "pinned"
        }
    return report
