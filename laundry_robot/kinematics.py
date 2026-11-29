"""Position-only kinematics in the SO-101 arm base frame. Geometry is from LeHome's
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
        return tip, basis, joints
    return tip, np.cross(axes, tip - joints).T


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
    tip, basis, _ = _tip_and_jacobian(target[start:start + 5], with_basis=True)
    return tip, basis


def gripper_link_origin(joints, arm):
    """Origin of the gripper link (the wrist roll joint) in that arm's base frame."""
    target, start = _checked(joints, arm)
    return _tip_and_jacobian(target[start:start + 5], with_basis=True)[2][4]


def absolute_target(joints, arm, goal):
    """Return a 12-angle target placing the gripper frame at goal, or raise."""
    target, start = _checked(joints, arm)
    goal = np.asarray(goal, dtype=float)
    if goal.shape != (3,) or not np.isfinite(goal).all():
        raise ValueError("expected a finite 3-vector in metres")
    # Solve from the present pose first so the answer stays near it. A few fixed
    # other starting poses rescue goals where that search stops at a joint limit.
    seeds = [target[start:start + 5].copy(), np.zeros(5),
             *np.random.default_rng(0).uniform(_limits[0], _limits[1], (6, 5))]
    for q in seeds:
        for _ in range(300):
            tip, jac = _tip_and_jacobian(q)
            residual = goal - tip
            if np.linalg.norm(residual) <= 0.0005:
                target[start:start + 5] = q
                return target.tolist()
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(3), residual)
            q[:] = np.clip(q + np.clip(dq, -0.08, 0.08), *_limits)
    raise ValueError("could not reach the requested position to within 0.5 mm in the arm model")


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


def cartesian_path(joints, goals, steps, ease=True):
    """Rows carrying one or both grippers in straight lines to base-frame goals."""
    if not goals or set(goals) - set(STARTS) or int(steps) < 1:
        raise ValueError("goals maps left and/or right to an XYZ position; steps is at least 1")
    current = np.array(joints, dtype=float).tolist()
    begin = {arm: gripper_pose(current, arm)[0] for arm in goals}
    rows = []
    for t in _ease(int(steps), ease):
        for arm, goal in goals.items():
            current = absolute_target(current, arm, begin[arm] + (np.asarray(goal, dtype=float) - begin[arm]) * t)
        previous = rows[-1] if rows else joints
        if np.abs(np.subtract(current, previous)).max() > 0.5:
            raise ValueError("no smooth straight-line path: a joint would jump more than 0.5 rad "
                             "in one step; use more steps or go through an intermediate pose")
        rows.append(current)
    return rows
