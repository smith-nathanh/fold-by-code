"""Aggregate simulator evidence for the operator, without returning Train identifiers."""
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path

from .train_variation import placement_digest


@dataclass
class _Episode:
    steps: int = 0
    initial_frame: bool = False
    reason: str | None = None
    garment: str | None = None
    placement: str | None = None


def _log_identity(task, pose):
    """Match bridge.Session._placement_id for sessions predating Train archives."""
    garment = task.get("garment_name")
    if not garment:
        return None, None
    garment_id = sha256(garment.encode()).hexdigest()
    if pose is None:
        pose = task.get("initial_pose")
    if isinstance(pose, list) and len(pose) == 6 and all(
            type(x) in (int, float) and math.isfinite(x) for x in pose):
        layout = ("pose", [float(x) or 0.0 for x in pose])
    elif "seed" in task:
        layout = ("seed", task["seed"])
    else:
        return garment_id, None
    return garment_id, placement_digest(garment, layout, task.get("train_variant"))


def _read_log(stream, episodes):
    current = None
    task = {}
    for line in stream:
        if '"submit"' in line:
            # Queued commands may be cancelled before the simulator executes them.
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue  # An interrupted job can leave an incomplete final line.
        kind = event.get("event")
        if kind == "progress" and current is not None:
            step = event["step"]
            current.initial_frame |= step == 0
            current.steps = max(current.steps, step)
        elif kind == "start":
            # A pre-frame simulator restart reuses the same episode number.
            current = episodes[event["episode"]]
            task = event.get("task", {})
            current.garment, current.placement = _log_identity(task, None)
        elif kind == "reset" and current is not None:
            info = event.get("garment_info") or {}
            poses = info.get("object_initial_pose") or {}
            current.garment, current.placement = _log_identity(task, poses.get("Garment"))
        elif kind == "episode_end":
            row = episodes[event["episode"]]
            row.reason = event["reason"]
            row.steps = event.get("targets_issued", row.steps)
            current = None


def summarize_practice(practice_dirs):
    """Summarize distinct downloaded Train sessions, including resumed attempts.

    Each allocated slot contributes to exactly one of physical_attempts,
    observation_only_resets, or other_zero_step_episodes. Unfinished slots are
    also flagged separately. Without final records, observed progress gives
    a lower bound on actions. Coverage counts only action-bearing episodes.
    """
    result = dict(sessions=0, missing_sessions=0, episodes=0, unfinished_episodes=0,
                  physical_attempts=0, observation_only_resets=0, other_zero_step_episodes=0,
                  robot_steps=0, unique_garments=0, unique_placements=0, repeated_attempts=0,
                  unidentified_attempts=0)
    records = {}
    for directory in dict.fromkeys(Path(p).resolve() for p in practice_dirs):
        episodes = defaultdict(_Episode)
        log = directory / "episode.jsonl"
        if log.is_file():
            with log.open() as stream:
                _read_log(stream, episodes)
        # Only this session's traces are published in its experience/ directory.
        session = directory
        for path in (directory / "experience").glob("*/meta.json"):
            try:
                meta = json.loads(path.read_text())
            except json.JSONDecodeError:
                continue  # The bridge log may survive a partial download.
            session = meta.get("session_id") or session
            row = episodes[meta["episode"]]
            row.initial_frame |= 0 in meta.get("frames", [])
            row.garment = meta.get("garment_id", row.garment)
            row.placement = meta.get("placement_id", row.placement)
            if row.reason is None:
                row.steps = meta["steps"]
                row.reason = meta["reason"]
        if not episodes:
            result["missing_sessions"] += 1
        # A session can appear in both an interrupted download and a later copy.
        for index, row in episodes.items():
            previous = records.get((session, index))
            if previous is None or (previous.reason is None and (row.reason or row.steps > previous.steps)):
                records[session, index] = row

    garments, placements = set(), set()
    for row in records.values():
        result["unfinished_episodes"] += row.reason is None
        if row.steps > 0:
            result["physical_attempts"] += 1
            result["robot_steps"] += row.steps
            if row.garment:
                garments.add(row.garment)
            if row.garment and row.placement:
                pair = (row.garment, row.placement)
                result["repeated_attempts"] += pair in placements
                placements.add(pair)
            else:
                result["unidentified_attempts"] += 1
        elif row.reason == "reset" and row.initial_frame:
            result["observation_only_resets"] += 1
        else:
            result["other_zero_step_episodes"] += 1
    result.update(sessions=len({session for session, _ in records}), episodes=len(records),
                  unique_garments=len(garments), unique_placements=len(placements))
    return result
