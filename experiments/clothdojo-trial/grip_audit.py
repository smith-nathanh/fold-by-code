"""Did the gripper hold cloth while closed, and let go when opened?

usage: python grip_audit.py ROLLOUT OUTPUT
Reads one full-state ClothDojo recording. Writes audit.json and cloth.npz (10 fps).
"""
import json
from pathlib import Path
import sys

import numpy as np

CLOSED, OPEN = .1, .7        # ClothDojo's own thresholds
NEAR, HELD, CLEAR = .010, .030, .030   # metres from the grip centre
FPS = 50


def centres(body_q, offset):
    """World position of a point fixed in one body. body_q is xyz + xyzw."""
    p, v, w = body_q[:, :3], body_q[:, 3:6], body_q[:, 6:]
    t = 2*np.cross(v, offset)
    return p + offset + w*t + np.cross(v, t)


def grips(openness):
    """(first closed frame, first frame open again) for each closing."""
    out, start = [], None
    for i in range(1, len(openness)):
        if start is None and openness[i-1] >= CLOSED > openness[i]:
            start = i
        elif start is not None and openness[i] > OPEN:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, None))
    return out


def audit(cloth, openness, centre, attached):
    rows = []
    for a, b in grips(openness):
        near = np.linalg.norm(cloth[a]-centre[a], axis=1) < NEAR
        end = (b if b is not None else len(cloth))-1
        row = dict(start_s=a/FPS, closed_s=(end-a+1)/FPS, vertices=int(near.sum()),
                   spring_attached=bool(attached[a:end+1].any()),
                   hand_travel_m=float(np.linalg.norm(np.diff(centre[a:end+1], axis=0), axis=1).sum()))
        if near.any():
            # Vertices follow the hand if they keep their place relative to it.
            gone = np.linalg.norm(cloth[end][near]-centre[end], axis=1)
            row["held_fraction"] = float((gone < HELD).mean())
            if b is not None:
                after = slice(b, min(len(cloth), b+FPS))
                d = np.linalg.norm(cloth[after][:, near]-centre[after][:, None], axis=2).min(1)
                clear = np.flatnonzero(d > CLEAR)
                row["released_within_s"] = float(clear[0]/FPS) if len(clear) else None
        rows.append(row)
    return rows


def main(source, output):
    from clothdojo.robots import robot_profile
    from clothdojo.trajectory import TrajectoryReader
    paths = sorted(Path(source, "trajectories").glob("*/manifest.json"))
    if len(paths) != 1:
        raise ValueError(f"expected one trajectory, found {len(paths)}")
    reader = TrajectoryReader(paths[0].parent)
    s = reader.state_arrays(("body_q", "particle_q", "gripper_open_state", "grasp_attached"))
    robot = reader.manifest.scene.robot_id
    profile = robot_profile(robot, assets_root="benchmark/assets")
    names = list(profile.body_names)
    result = dict(robot=robot, frames=len(s["particle_q"]), vertices=int(s["particle_q"].shape[1]),
                  finite=bool(np.isfinite(s["particle_q"]).all()),
                  any_spring_attachment=bool(s["grasp_attached"].any()), sides={})
    for side, frame in enumerate(profile.attach_frames):
        body = names.index(frame.parent_body)
        c = centres(s["body_q"][:, body], np.asarray(frame.position))
        result["sides"][("left", "right")[side]] = audit(
            s["particle_q"], s["gripper_open_state"][:, side], c, s["grasp_attached"][:, side])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output/"cloth.npz", xyz=s["particle_q"][::5], body_q=s["body_q"][::5],
                        openness=s["gripper_open_state"][::5])
    (output/"audit.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
