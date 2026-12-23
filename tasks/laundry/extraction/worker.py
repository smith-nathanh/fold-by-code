"""Observation-only policy process. Executed as source by the sandbox launcher."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Camera:
    rgb: np.ndarray
    depth: np.ndarray
    intrinsics: np.ndarray
    world_from_camera: np.ndarray

    def points(self, u, v):
        z = self.depth[v, u]
        uv1 = np.stack(np.broadcast_arrays(u, v, 1.), axis=-1)
        rays = uv1 @ np.linalg.inv(self.intrinsics).T
        p = (rays*z[..., None]) @ self.world_from_camera[:3, :3].T
        return np.where((z > 0)[..., None], p + self.world_from_camera[:3, 3], np.nan)


def pack(view):
    result = {k: view[k] for k in ("time", "command", "qpos", "qvel")}
    for i, camera in enumerate(view["cameras"]):
        for key in Camera.__annotations__:
            result[f"cam{i}_{key}"] = getattr(camera, key)
    return result


def unpack(data):
    cameras = tuple(Camera(*(data[f"cam{i}_{k}"] for k in Camera.__annotations__))
                    for i in range(3))
    return dict(time=float(data["time"]), command=data["command"], qpos=data["qpos"],
                qvel=data["qvel"], cameras=cameras)


if __name__ == "__main__":
    import io
    import json
    import resource
    import sys

    resource.setrlimit(resource.RLIMIT_CPU, (8, 8))
    resource.setrlimit(resource.RLIMIT_FSIZE, (65536, 65536))
    source, step = json.loads(sys.stdin.buffer.readline())
    with np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False) as data:
        view = unpack(data)
    namespace = {"__name__": "policy"}
    exec(compile(source, "policy.py", "exec"), namespace)
    result = namespace["act"](view, step)
    print(json.dumps(result, default=lambda a: a.tolist(), allow_nan=False))
