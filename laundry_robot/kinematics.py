"""Position-only IK in the SO-101 arm base frame. Geometry is from LeHome's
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


def _tip_and_jacobian(q):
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
    return tip, np.cross(axes, tip - joints).T


def relative_target(joints, arm, delta):
    """Return a 12-angle target or raise if the requested offset is unreachable."""
    if arm not in ("left", "right"):
        raise ValueError("arm must be left or right")
    target = np.array(joints, dtype=float)
    delta = np.asarray(delta, dtype=float)
    if (target.shape != (12,) or delta.shape != (3,) or
            not np.isfinite(target).all() or not np.isfinite(delta).all()):
        raise ValueError("expected 12 finite joint angles and a 3-vector in metres")
    start = 0 if arm == "left" else 6
    q = target[start:start + 5]
    goal = _tip_and_jacobian(q)[0] + delta
    for _ in range(120):
        tip, jac = _tip_and_jacobian(q)
        residual = goal - tip
        if np.linalg.norm(residual) <= 0.0005 and np.all(q >= _limits[0]) and np.all(q <= _limits[1]):
            return target.tolist()
        dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(3), residual)
        q[:] = np.clip(q + np.clip(dq, -0.08, 0.08), *_limits)
    raise ValueError("could not reach the requested offset to within 0.5 mm in the arm model")
