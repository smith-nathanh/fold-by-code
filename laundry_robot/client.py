import base64
import json
import os
from pathlib import Path
import struct
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import zlib


class Robot:
    """A terminal client. Separate invocations can observe the same paused turn."""

    def __init__(self, url=None):
        self.url = (url or os.environ.get("LAUNDRY_URL", "http://127.0.0.1:8765")).rstrip("/")

    def _post(self, path, body):
        request = Request(self.url + path, json.dumps(body).encode(),
                          {"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=560) as response:
                return json.load(response)
        except HTTPError as error:
            raise RuntimeError(error.read().decode()) from error

    def observe(self):
        return self._post("/actor/observe", {})

    def submit(self, frame, targets):
        """Submit 1–32 successive bimanual targets and await a new frame or ending."""
        self._post("/actor/submit", {"frame": frame, "targets": targets})
        return self.observe()

    @staticmethod
    def ik(obs, arm, delta):
        """Plan a base-frame XYZ displacement in metres without moving."""
        from .kinematics import relative_target
        return relative_target(obs["joints"], arm, delta)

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
