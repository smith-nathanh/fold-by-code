import base64
import json
import os
from pathlib import Path
import struct
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import zlib


class Robot:
    """A terminal client. Separate invocations can observe the same paused turn."""

    def __init__(self, url=None):
        self.url = (url or os.environ.get("LAUNDRY_URL", "http://127.0.0.1:8765")).rstrip("/")
        self._scene = None

    def _post(self, path, body):
        request = Request(self.url + path, json.dumps(body).encode(),
                          {"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=560) as response:
                return json.load(response)
        except HTTPError as error:
            raise RuntimeError(error.read().decode()) from error

    def observe(self):
        """Current paused frame, with each gripper's modelled pose and the time left."""
        obs = self._post("/actor/observe", {})
        if not obs.get("done"):
            obs["grippers"] = {arm: self.fk(obs["joints"], arm)["position"]
                               for arm in ("left", "right")}
            try:
                obs["grippers_world"] = {arm: self.to_world(arm, obs["grippers"][arm])
                                         for arm in ("left", "right")}
            except RuntimeError:
                pass  # no scene calibration from this simulator
            session = Path(__file__).resolve().parent.parent / "session.json"
            if session.exists():
                deadline = json.loads(session.read_text())["deadline_unix"]
                obs["session_seconds_left"] = round(deadline - time.time(), 1)
        return obs

    def spec(self):
        """Fixed facts about this robot and episode: limits, units, frames, budgets."""
        from .kinematics import ARM_JOINTS, ARM_LIMITS
        facts = self._post("/actor/spec", {})
        scene = facts.get("scene") or {}
        gripper = (scene.get("left_joint_limits") or [None] * 6)[5]
        return {
            **facts,
            "action": "12 absolute joint position targets in radians, left arm then right",
            "arm_joint_order": ARM_JOINTS + ["gripper"],
            "arm_joint_limits_rad": dict(zip(ARM_JOINTS, ARM_LIMITS)),
            "gripper_limits_rad": gripper,
            "frames": "The world frame is in metres with z up. Each arm also has its own base "
                      "frame; kinematics and IK goals for an arm are in that arm's base frame. "
                      "to_world and to_base convert between them.",
            "top_camera": "640x480 pinhole. scene.top_camera_intrinsics is the 3x3 pixel "
                          "matrix. Camera axes are x right, y down, z forward. Depth is metres "
                          "along the view axis.",
            "kinematics": "Position-only model of the arm from its URDF. It ignores "
                          "collisions, the table, the cloth and actuator lag.",
        }

    def submit(self, frame, targets):
        """Submit successive bimanual targets and await a new frame or ending."""
        self._post("/actor/submit", {"frame": frame, "targets": targets})
        return self.observe()

    def scene(self):
        """Fixed geometry reported by the simulator: arm bases and the top camera."""
        if self._scene is None:
            from .scene import Scene
            self._scene = Scene(self._post("/actor/spec", {}).get("scene"))
        return self._scene

    def to_world(self, arm, point):
        """World XYZ of a point given in that arm's base frame."""
        return self.scene().to_world(arm, point).tolist()

    def to_base(self, arm, point):
        """That arm's base-frame XYZ of a world point, ready for ik_to."""
        return self.scene().to_base(arm, point).tolist()

    @staticmethod
    def depth(obs):
        """Top-camera depth in metres as a (480, 640) array; 0 means no reading."""
        from .scene import decode_depth
        return decode_depth(obs.get("depth"))

    def locate(self, obs, u, v):
        """World XYZ of what the top camera sees at image column u, row v."""
        import numpy as np
        depth = self.depth(obs)
        u, v = int(round(u)), int(round(v))
        if not (0 <= v < depth.shape[0] and 0 <= u < depth.shape[1]):
            raise ValueError("pixel is outside the image")
        patch = depth[max(v-1, 0):v+2, max(u-1, 0):u+2]
        if not (patch > 0).any():
            raise ValueError("no depth reading at that pixel")
        z = float(np.median(patch[patch > 0]))
        scene = self.scene()
        camera = [(u - scene.cx) * z / scene.fx, (v - scene.cy) * z / scene.fy, z]
        return (scene.camera_rotation @ camera + scene.camera_position).tolist()

    def pixel(self, point):
        """Top-image (column, row) where a world point appears."""
        u, v, _ = self.scene().pixel(point)
        return [float(u), float(v)]

    def cloud(self, obs, stride=4):
        """World points seen by the top camera and their pixels, as two arrays."""
        return self.scene().cloud(self.depth(obs), stride)

    @staticmethod
    def fk(joints, arm):
        """Modelled gripper position (m) and 3x3 orientation for a 12-angle pose."""
        from .kinematics import gripper_pose
        position, orientation = gripper_pose(joints, arm)
        return {"position": position.tolist(), "orientation": orientation.tolist()}

    @staticmethod
    def ik(obs, arm, delta):
        """Plan a base-frame XYZ displacement in metres without moving."""
        from .kinematics import relative_target
        return relative_target(obs["joints"], arm, delta)

    @staticmethod
    def ik_to(joints, arm, position):
        """Plan a 12-angle target placing that gripper at a base-frame XYZ position."""
        from .kinematics import absolute_target
        return absolute_target(joints, arm, position)

    @staticmethod
    def joint_path(start, end, steps, ease=True):
        """Rows easing every joint from one 12-angle pose to another."""
        from .kinematics import joint_path
        return joint_path(start, end, steps, ease)

    @staticmethod
    def cartesian_path(joints, goals, steps, ease=True):
        """Rows moving grippers in straight lines, e.g. goals={"left": [x, y, z]}."""
        from .kinematics import cartesian_path
        return cartesian_path(joints, goals, steps, ease)

    @staticmethod
    def photo(obs, camera, path):
        """Write a PNG from this exact observation without advancing physics."""
        image = obs["images"][camera]
        h, w, channels = image["shape"]
        raw = base64.b64decode(image["base64"], validate=True)
        if image["dtype"] != "uint8" or channels not in (3, 4) or len(raw) != h*w*channels:
            raise ValueError("expected a packed uint8 RGB or RGBA image")
        stride = w * channels
        rows = b"".join(b"\0" + raw[i:i+stride] for i in range(0, len(raw), stride))

        def chunk(kind, data):
            return (struct.pack(">I", len(data)) + kind + data
                    + struct.pack(">I", zlib.crc32(kind + data)))

        header = struct.pack(">IIBBBBB", w, h, 8, {3: 2, 4: 6}[channels], 0, 0, 0)
        Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                               + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
