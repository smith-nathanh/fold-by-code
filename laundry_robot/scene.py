"""Geometry of the fixed scene: one world frame, both arm bases, the top camera.

The numbers come from the simulator at the start of the episode. Camera axes
follow the ROS convention: +x right, +y down, +z forward along the view.
"""
import base64

import numpy as np

ARMS = ("left", "right")


def _rotation(quat_wxyz):
    w, x, y, z = np.asarray(quat_wxyz, dtype=float) / np.linalg.norm(quat_wxyz)
    return np.array([[1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
                     [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
                     [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]])


class Scene:
    def __init__(self, facts):
        needed = [f"{arm}_base_{part}" for arm in ARMS for part in ("position", "quat_wxyz")]
        needed += ["top_camera_position", "top_camera_quat_ros_wxyz", "top_camera_intrinsics"]
        missing = [name for name in needed if name not in (facts or {})]
        if missing:
            raise RuntimeError(f"scene calibration unavailable: missing {missing}")
        self.base = {arm: (np.array(facts[f"{arm}_base_position"], dtype=float),
                           _rotation(facts[f"{arm}_base_quat_wxyz"])) for arm in ARMS}
        self.camera_position = np.array(facts["top_camera_position"], dtype=float)
        self.camera_rotation = _rotation(facts["top_camera_quat_ros_wxyz"])
        k = np.array(facts["top_camera_intrinsics"], dtype=float)
        self.fx, self.fy, self.cx, self.cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]

    def to_world(self, arm, point):
        position, rotation = self.base[arm]
        return position + rotation @ np.asarray(point, dtype=float)

    def to_base(self, arm, point):
        position, rotation = self.base[arm]
        return rotation.T @ (np.asarray(point, dtype=float) - position)

    def pixel(self, point):
        """Image column and row of a world point, and its depth along the view."""
        x, y, z = self.camera_rotation.T @ (np.asarray(point, dtype=float) - self.camera_position)
        if z <= 0:
            raise ValueError("point is behind the top camera")
        return self.fx * x / z + self.cx, self.fy * y / z + self.cy, z

    def cloud(self, depth, stride=1):
        """World points for a depth image, one row per pixel sampled, plus their (u, v)."""
        rows, cols = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
        z = depth[rows, cols]
        valid = z > 0
        u, v, z = cols[valid], rows[valid], z[valid]
        camera = np.stack([(u - self.cx) * z / self.fx, (v - self.cy) * z / self.fy, z], axis=1)
        return camera @ self.camera_rotation.T + self.camera_position, np.stack([u, v], axis=1)


def decode_depth(image):
    """Depth in metres along the view axis as a (rows, columns) array. 0 means no reading."""
    if not image:
        raise RuntimeError("this observation has no depth image")
    raw = np.frombuffer(base64.b64decode(image["base64"]), dtype=image["dtype"])
    depth = raw.reshape(image["shape"]).astype(np.float32)
    if image["dtype"] == "uint16":  # millimetres; the top value marks out-of-range
        depth[raw.reshape(image["shape"]) == 65535] = 0
        depth /= 1000
    return depth
