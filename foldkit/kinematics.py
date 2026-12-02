"""Kinematics in the SO-101 arm base frame, whose z axis is vertical. Geometry is from LeHome's
asset_challenge/robots/so101_new_calib.urdf, base_link to gripper_frame_link.
Source URDF SHA-256: 3a65d2d35e68a8d2f0c2cc176d19b884506543c93ba72980145b80abe276022c.
"""
import json
from pathlib import Path

import numpy as np


def rotation(roll, pitch, yaw):
    cr, cp, cy = np.cos([roll, pitch, yaw])
    sr, sp, sy = np.sin([roll, pitch, yaw])
    return np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                     [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                     [-sp, cp*sr, cp*cr]])


_chain = json.loads(Path(__file__).with_name("so101_chain.json").read_text())
_origins = [(rotation(*j["rpy"]), np.array(j["xyz"])) for j in _chain]
_limits = np.array([j["limits"] for j in _chain if "limits" in j]).T
ARM_JOINTS = [j["name"] for j in _chain if "limits" in j]
ARM_LIMITS = _limits.T.tolist()
STARTS = {"left": 0, "right": 6}
_TILT_ARM = 0.1  # metres of position error weighed the same as one radian of tilt


def _tip_and_jacobian(q, with_basis=False):
    basis = np.eye(3)
    tip = np.zeros(3)
    joints, axes = [], []
    for i, (fixed_rotation, offset) in enumerate(_origins):
        tip = tip + basis @ offset
        basis = basis @ fixed_rotation
        if i < len(q):
            joints.append(tip)
            axes.append(basis[:, 2])
            basis = basis @ rotation(0, 0, q[i])
    if with_basis:
        return tip, basis, joints, axes
    return tip, np.cross(axes, tip - joints).T


_PAN_ROTATION = _origins[0][0]
_PAN_AXIS = _PAN_ROTATION[:, 2]
_OUTWARD_AT_ZERO = _tip_and_jacobian([0, 0, 0, 0, 0], with_basis=True)[1][:, 2]
_OUTWARD_LOCAL = _PAN_ROTATION.T @ _OUTWARD_AT_ZERO


def _outward(pan):
    """Horizontal outward unit vector for a given shoulder_pan angle."""
    return _PAN_ROTATION @ (rotation(0, 0, pan) @ _OUTWARD_LOCAL)


def _checked(joints, arm):
    if arm not in STARTS:
        raise ValueError("arm must be left or right")
    target = np.array(joints, dtype=float)
    if target.shape != (12,) or not np.isfinite(target).all():
        raise ValueError("expected 12 finite joint angles")
    return target, STARTS[arm]


def gripper_pose(joints, arm):
    """Gripper-frame position (m) and 3x3 orientation in that arm's base frame."""
    target, start = _checked(joints, arm)
    tip, basis, _, _ = _tip_and_jacobian(target[start:start + 5], with_basis=True)
    return tip, basis


def gripper_link_origin(joints, arm):
    """Origin of the gripper link (the wrist roll joint) in that arm's base frame."""
    target, start = _checked(joints, arm)
    return _tip_and_jacobian(target[start:start + 5], with_basis=True)[2][4]


def _tilt_parts(q):
    """Vertical and outward parts of the gripper's forward axis for five arm angles."""
    forward = _tip_and_jacobian(q, with_basis=True)[1][:, 2]
    outward = _outward(q[0])
    return forward[2], forward @ outward


def gripper_tilt(joints, arm):
    """Angle in radians of the gripper's forward axis from straight down.

    Positive leans the fingertips away from the arm's base, negative toward it.
    """
    target, start = _checked(joints, arm)
    vertical, outward = _tilt_parts(target[start:start + 5])
    return float(np.arctan2(outward, -vertical))


def absolute_target(joints, arm, goal, tilt=None, roll=None):
    """Return a 12-angle target placing the gripper frame at goal, or raise.

    The arm has five joints, so beside position it can hold two more things:
    tilt, the angle of the gripper's forward axis from straight down (0 points
    down, pi/2 is level and pointing away from the base, negative leans back
    toward the base), and roll, the wrist roll joint angle. Either may be left
    free.
    """
    target, start = _checked(joints, arm)
    goal = np.asarray(goal, dtype=float)
    if goal.shape != (3,) or not np.isfinite(goal).all():
        raise ValueError("expected a finite 3-vector in metres")
    free = 5
    if roll is not None:
        if not _limits[0, 4] <= roll <= _limits[1, 4]:
            raise ValueError("roll is outside the wrist roll joint's limits")
        target[start + 4] = roll
        free = 4
    if tilt is not None:
        if not -np.pi <= tilt <= np.pi:
            raise ValueError("tilt is an angle between -pi and pi")
        # Scaled so 0.5 mm of residual is 5 milliradians of tilt.
        goal = np.append(goal, [-np.cos(tilt) * _TILT_ARM, np.sin(tilt) * _TILT_ARM])
    low, high = _limits[0, :free], _limits[1, :free]

    def reach(q):
        full = np.append(q, target[start + free:start + 5])
        tip, basis, joint_pos, axes = _tip_and_jacobian(full, with_basis=True)
        j_pos = np.cross(axes[:free], tip - np.asarray(joint_pos[:free])).T
        if tilt is None:
            return tip, j_pos
        forward = basis[:, 2]
        outward = _outward(full[0])
        dfwd = np.cross(axes[:free], forward)
        d_vert = dfwd[:, 2]
        d_out = dfwd @ outward
        d_out[0] += forward @ np.cross(_PAN_AXIS, outward)
        j_tilt = np.vstack([d_vert, d_out]) * _TILT_ARM
        value = np.append(tip, [forward[2] * _TILT_ARM, (forward @ outward) * _TILT_ARM])
        return value, np.vstack([j_pos, j_tilt])

    # Solve from the present pose first so the answer stays near it. A few fixed
    # other starting poses rescue goals where that search stops at a joint limit.
    seeds = [target[start:start + free].copy(), np.zeros(free),
             *np.random.default_rng(0).uniform(low, high, (6, free))]
    eye = 1e-4 * np.eye(free)
    best_norm = float("inf")
    best_pos_m = float("inf")
    best_tilt_rad = 0.0
    for q in seeds:
        for _ in range(300):
            value, jac = reach(q)
            residual = goal - value
            norm = float(np.linalg.norm(residual))
            if norm <= 0.0005:
                target[start:start + free] = q
                return target.tolist()
            if norm < best_norm:
                best_norm = norm
                best_pos_m = float(np.linalg.norm(residual[:3]))
                if tilt is not None:
                    got = float(np.arctan2(value[4], -value[3]))
                    best_tilt_rad = abs((got - tilt + np.pi) % (2 * np.pi) - np.pi)
            dq = np.linalg.solve(jac.T @ jac + eye, jac.T @ residual)
            q[:] = np.clip(q + np.clip(dq, -0.08, 0.08), low, high)
    detail = f"best position error {best_pos_m * 1000:.1f} mm"
    if tilt is not None:
        detail += f", tilt error {np.degrees(best_tilt_rad):.1f} deg"
    raise ValueError(f"could not reach the requested pose to within 0.5 mm in the arm model ({detail})")


def relative_target(joints, arm, delta):
    """Return a 12-angle target or raise if the requested offset is unreachable."""
    delta = np.asarray(delta, dtype=float)
    if delta.shape != (3,) or not np.isfinite(delta).all():
        raise ValueError("expected 12 finite joint angles and a 3-vector in metres")
    return absolute_target(joints, arm, gripper_pose(joints, arm)[0] + delta)


def _ease(steps, ease):
    t = np.arange(1, steps + 1) / steps
    return t * t * (3 - 2 * t) if ease else t


def joint_path(start, end, steps, ease=True):
    """Rows moving every joint from start to end; the last row equals end."""
    a, b = np.array(start, dtype=float), np.array(end, dtype=float)
    if a.shape != (12,) or b.shape != (12,) or int(steps) < 1:
        raise ValueError("expected two 12-angle poses and at least one step")
    return [(a + (b - a) * t).tolist() for t in _ease(int(steps), ease)]


def _resolve_channel(spec, arm, default):
    """Turn None, a scalar, a (start, end) pair, or a dict by arm into a (start, end) pair or None."""
    value = spec.get(arm) if isinstance(spec, dict) else spec
    if value is None:
        return None
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError("an interpolated angle must be a (start, end) pair")
        start, end = value
        return (default if start is None else float(start),
                default if end is None else float(end))
    scalar = float(value)
    return (scalar, scalar)


def cartesian_path(joints, goals, steps, ease=True, tilt=None, roll=None, gripper=None):
    """Rows carrying one or both grippers in straight lines to base-frame goals.

    tilt, roll and gripper may each be a number (held constant), a (start, end)
    pair interpolated smoothly along the path (with None meaning the starting
    value), or a dict mapping arm name to either form.
    """
    if not goals or set(goals) - set(STARTS) or int(steps) < 1:
        raise ValueError("goals maps left and/or right to an XYZ position; steps is at least 1")

    current = np.array(joints, dtype=float).tolist()
    begin = {arm: gripper_pose(current, arm)[0] for arm in goals}
    tilts = {arm: _resolve_channel(tilt, arm, gripper_tilt(current, arm)) for arm in goals}
    rolls = {arm: _resolve_channel(roll, arm, current[STARTS[arm] + 4]) for arm in goals}
    grip_arms = set(goals) | (set(gripper) & set(STARTS) if isinstance(gripper, dict) else set())
    grippers = {arm: _resolve_channel(gripper, arm, current[STARTS[arm] + 5]) for arm in grip_arms}
    rows = []
    for t in _ease(int(steps), ease):
        for arm, goal in goals.items():
            point = begin[arm] + (np.asarray(goal, dtype=float) - begin[arm]) * t
            ti = None if tilts[arm] is None else tilts[arm][0] + (tilts[arm][1] - tilts[arm][0]) * t
            ro = None if rolls[arm] is None else rolls[arm][0] + (rolls[arm][1] - rolls[arm][0]) * t
            current = absolute_target(current, arm, point, ti, ro)
        for arm, span in grippers.items():
            if span is not None:
                current[STARTS[arm] + 5] = float(span[0] + (span[1] - span[0]) * t)
        previous = rows[-1] if rows else joints
        if np.abs(np.subtract(current, previous)).max() > 0.5:
            raise ValueError("no smooth straight-line path: a joint would jump more than 0.5 rad "
                             "in one step; use more steps, or first move to the starting tilt "
                             "and roll with joint_path")
        rows.append(current)
    return rows
