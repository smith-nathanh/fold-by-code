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


def _tilt_parts(q):
    """Vertical and outward parts of the gripper's forward axis for five arm angles."""
    forward = _tip_and_jacobian(q, with_basis=True)[1][:, 2]
    # With every joint but the pan at zero the forward axis is level and points
    # away from the base, which gives the outward direction for this pan angle.
    outward = _tip_and_jacobian([q[0], 0, 0, 0, 0], with_basis=True)[1][:, 2]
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
        if tilt is None:
            tip, jac = _tip_and_jacobian(full)
            return tip, jac[:, :free]
        tip = _tip_and_jacobian(full, with_basis=True)[0]
        return np.append(tip, np.multiply(_tilt_parts(full), _TILT_ARM)), None

    def jacobian(q, value):
        columns = []
        for i in range(free):
            moved = q.copy()
            moved[i] += 1e-6
            columns.append((reach(moved)[0] - value) / 1e-6)
        return np.array(columns).T

    # Solve from the present pose first so the answer stays near it. A few fixed
    # other starting poses rescue goals where that search stops at a joint limit.
    seeds = [target[start:start + free].copy(), np.zeros(free),
             *np.random.default_rng(0).uniform(low, high, (6, free))]
    for q in seeds:
        for _ in range(300):
            value, jac = reach(q)
            residual = goal - value
            if np.linalg.norm(residual) <= 0.0005:
                target[start:start + free] = q
                return target.tolist()
            if jac is None:
                jac = jacobian(q, value)
            dq = np.linalg.solve(jac.T @ jac + 1e-4 * np.eye(free), jac.T @ residual)
            q[:] = np.clip(q + np.clip(dq, -0.08, 0.08), low, high)
    raise ValueError("could not reach the requested pose to within 0.5 mm in the arm model")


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


def cartesian_path(joints, goals, steps, ease=True, tilt=None, roll=None):
    """Rows carrying one or both grippers in straight lines to base-frame goals.

    tilt and roll, each a number for every arm moved or a dict by arm, are held
    at every row; see absolute_target.
    """
    if not goals or set(goals) - set(STARTS) or int(steps) < 1:
        raise ValueError("goals maps left and/or right to an XYZ position; steps is at least 1")

    def held(value, arm):
        return value.get(arm) if isinstance(value, dict) else value

    current = np.array(joints, dtype=float).tolist()
    begin = {arm: gripper_pose(current, arm)[0] for arm in goals}
    rows = []
    for t in _ease(int(steps), ease):
        for arm, goal in goals.items():
            point = begin[arm] + (np.asarray(goal, dtype=float) - begin[arm]) * t
            current = absolute_target(current, arm, point, held(tilt, arm), held(roll, arm))
        previous = rows[-1] if rows else joints
        if np.abs(np.subtract(current, previous)).max() > 0.5:
            raise ValueError("no smooth straight-line path: a joint would jump more than 0.5 rad "
                             "in one step; use more steps, or first move to the starting tilt "
                             "and roll with joint_path")
        rows.append(current)
    return rows
