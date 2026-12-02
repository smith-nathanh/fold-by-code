"""Write a simulator camera image as a PNG using only the standard library."""
import base64
from pathlib import Path
import struct
import zlib


def decode_rgb(image):
    """Decode a simulator RGB/RGBA camera dict into a (H, W, C) uint8 numpy array."""
    import numpy as np

    h, w, channels = image["shape"]
    raw = base64.b64decode(image["base64"], validate=True)
    if image["dtype"] != "uint8" or channels not in (3, 4) or len(raw) != h * w * channels:
        raise ValueError("expected a packed uint8 RGB or RGBA image")
    return np.frombuffer(raw, dtype=np.uint8).reshape((h, w, channels)).copy()


def write_png(image, path, level=6):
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
                           + chunk(b"IDAT", zlib.compress(rows, level)) + chunk(b"IEND", b""))
