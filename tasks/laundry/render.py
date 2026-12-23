"""Offline, two-view inspection of a recorded laundry contact test.

    python -m tasks.laundry.render run.npz clip.mp4
    python -m tasks.laundry.render run.npz pair.mp4 --compare other.npz --speed 0.5
    python -m tasks.laundry.render fixed.npz pair.mp4 --compare-controller depth.npz
    python -m tasks.laundry.render old.npz pair.mp4 --compare-settling new.npz --speed 0.5

The views are orthographic. Static geometry is deliberately drawn behind
the cloth to expose contact inside the basket. Use the scorer for mesh checks.
"""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .control import DECISION_S


WIDTH, HEIGHT = 856, 810
BOTTOM, TOP = (39, 113, 183), (235, 111, 49)
INK = (27, 48, 67)
SIGNS = np.array(list(product((-1, 1), repeat=3)))
# The camera looks from +X, -Y, +Z. Only three faces of each box are visible.
FACES = np.array([[4, 6, 7, 5], [0, 4, 5, 1], [1, 5, 7, 3]])


def _basis(elevation, yaw):
    e, a = np.radians([elevation, yaw])
    right = np.array([np.cos(a), np.sin(a), 0])
    near = np.array([np.cos(e)*np.sin(a), -np.cos(e)*np.cos(a), np.sin(e)])
    return np.stack([right, np.cross(right, near), near], axis=1)


def _polygons(draw, points, faces, colors, outline=None):
    """Paint back to front using face centers, adequate for a fine cloth mesh."""
    projected = points[faces]
    order = projected[:, :, 2].mean(axis=1).argsort()
    coords = np.rint(projected[order, :, :2]).astype(int).reshape(len(faces), -1)
    for xy, rgb in zip(coords.tolist(), colors[order].tolist()):
        draw.polygon(xy, fill=tuple(rgb), outline=outline)


def _cloth_colors(vertices, faces, base):
    a, b, c = vertices[faces].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a).astype(float, copy=False)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-14)
    # Cloth is visible from either side, including the backs of folds.
    light = 0.52 + 0.6 * np.abs(normal @ [-0.4, -0.45, 0.8])
    return np.clip(base * light[:, None], 0, 255).astype(np.uint8)


def _view(bounds, top, height, elevation, yaw, label):
    """Fit once over the entire capture to avoid camera motion."""
    basis = _basis(elevation, yaw)
    extent = bounds @ basis
    low, high = extent.min(axis=0), extent.max(axis=0)
    scale = min((WIDTH - 100) / (high[0] - low[0]), (height - 44) / (high[1] - low[1]))
    offset = np.array([WIDTH/2, top + height/2, 0]) - scale * (low + high)/2
    return scale * basis, offset, label, top


def _geometry(data):
    jaws = data["jaws"][:, :, None, :] + data["finger_half"] * SIGNS
    boxes = data["boxes"]
    return data["xyz"], jaws, boxes[:, None, :3] + boxes[:, None, 3:] * SIGNS


def _views(*geometry):
    bounds = np.vstack([points.reshape(-1, 3) for points in geometry])
    return [_view(bounds, 68, 370, 62, 12, "Oblique"),
            _view(bounds, 438, 324, 8, 0, "Side")]


def _backdrop(views, boxes, speed, title, subtitle):
    image = Image.new("RGB", (WIDTH, HEIGHT), "#f6f8fb")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, WIDTH, 64), fill=INK)
    draw.text((28, 6 if subtitle else 18), title, font=ImageFont.load_default(24), fill="white")
    if subtitle:
        draw.text((28, 36), subtitle, font=ImageFont.load_default(16), fill="#c7d9e9")
    font = ImageFont.load_default(17)
    for x, name, color in [(326, "Lower shirt", BOTTOM), (462, "Upper shirt", TOP),
                           (597, "Jaws", (135, 159, 180))]:
        draw.rounded_rectangle((x, 25, x+15, 40), radius=3, fill=color)
        draw.text((x+23, 21), name, fill="white", font=font)
    faces = (FACES + 8 * np.arange(len(boxes))[:, None, None]).reshape(-1, 4)
    colors = np.tile([[205, 215, 225], [217, 226, 234], [232, 238, 244]], (len(boxes), 1))
    for matrix, offset, label, top in views:
        draw.line((28, top, WIDTH-28, top), fill="#c9d6e0")
        draw.text((28, top+12), label, fill=INK, font=font)
        if len(boxes):
            _polygons(draw, boxes.reshape(-1, 3) @ matrix + offset, faces, colors, "#a7bac8")
    draw.text((28, HEIGHT - 35), "Diagnostic render   /   Basket walls shown behind cloth",
              fill="#577084", font=font)
    draw.text((WIDTH - 28, HEIGHT - 35), f"{speed:g}x playback", anchor="ra", fill="#577084", font=font)
    return image


def _settling(data):
    return int(data.get("settle_iterations", data["iterations"]))


def frames(data, fps=24, speed=1.0, *, views=None, show_controller=False, settling=False):
    """Resample to a constant frame rate by picking the closest recorded state."""
    time = data["time"].astype(float)
    xyz, jaws, boxes = _geometry(data)
    triangles, offsets = data["triangles"], data["offsets"]
    if not len(time) or not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
        raise ValueError("expected finite, increasing frame times")
    if len(xyz) != len(time) or len(jaws) != len(time):
        raise ValueError("time, xyz and jaws must have the same frame count")
    if not (0 == offsets[0] < offsets[1] < offsets[2] == xyz.shape[1]):
        raise ValueError("offsets must delimit two nonempty cloth meshes")
    if not all(np.isfinite(a).all() for a in (xyz, jaws, boxes)):
        raise ValueError("cannot render non-finite positions")
    if fps <= 0 or not np.isfinite(speed) or speed <= 0:
        raise ValueError("fps and speed must be positive")

    # Convert two sets of jaw faces to triangles so they can be sorted with the cloth.
    fingers = FACES[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3) + xyz.shape[1]
    faces = np.vstack([triangles, fingers, fingers + 8])
    jaw_colors = np.repeat([[31, 46, 63], [61, 80, 99], [108, 132, 151]] * 2, 2, axis=0)
    base = np.where(triangles[:, :1] < offsets[1], BOTTOM, TOP)
    if views is None:
        views = _views(xyz, jaws, boxes)
    title, subtitle = "Laundry contact test", ""
    if all(k in data for k in ("solver", "case", "seed")):
        solver = {"nedo": "NeDO", "vbd": "Newton VBD"}[str(data["solver"])]
        title = f"{solver}   /   {data['case']} {data['seed']}"
        if show_controller or "controller" in data:
            controller = str(data.get("controller", "fixed"))
            title = {"fixed": "Fixed pinch", "depth": "Depth-guided"}.get(controller, controller)
            subtitle = f"{solver}   /   {data['case']}   /   seed {data['seed']}"
            if settling:
                subtitle = f"{solver}   /   seed {data['seed']}   /   {title}"
                title = f"Drop / {_settling(data)} iterations"
    image = _backdrop(views, boxes, speed, title, subtitle)
    clock = ImageFont.load_default(23)
    intervals = int(np.ceil((time[-1] - time[0]) * fps / speed))
    times = time[0] + np.arange(intervals + 1) * speed / fps
    for i in np.searchsorted((time[:-1] + time[1:])/2, times):
        points = np.vstack([xyz[i], jaws[i].reshape(-1, 3)])
        colors = np.vstack([_cloth_colors(xyz[i], triangles, base), jaw_colors])
        frame = image.copy()
        draw = ImageDraw.Draw(frame)
        for matrix, offset, _, _ in views:
            _polygons(draw, points @ matrix + offset, faces, colors)
        draw.text((WIDTH-28, 18), f"{time[i]:.2f} s", font=clock, fill="white", anchor="ra")
        progress = (time[i]-time[0]) / (time[-1]-time[0]) if len(time) > 1 else 1
        draw.line((0, 65, int(progress * WIDTH), 65), fill=TOP, width=4)
        yield frame


def comparison(left, right, fps=24, speed=1.0, *, controllers=False, settling=False):
    """Match the camera and time base, allowing feedback after a different drop."""
    fields = ("time", "boxes", "finger_half", "offsets", "triangles")
    fields += ("solver", "case", "seed", "rest") if controllers or settling else ("jaws",)
    if settling:
        fields += ("hz", "iterations")
        # The original fixed-motion captures predate split metadata.
        if "split" in left and "split" in right:
            fields += ("split",)
        if "decision_step" in left or "decision_step" in right:
            fields += ("decision_step",)
    for field in fields:
        if field not in left or field not in right or not np.array_equal(left[field], right[field]):
            raise ValueError(f"unmatched {field}")
    if not np.array_equal(left["xyz"][0], right["xyz"][0]):
        raise ValueError("unmatched initial cloth")
    if controllers and not np.array_equal(left["jaws"][0], right["jaws"][0]):
        raise ValueError("unmatched initial jaws")
    if settling:
        if str(left["case"]) != "drop" or _settling(left) == _settling(right):
            raise ValueError("expected drop captures with different settling iterations")
        controller = str(left.get("controller", "fixed"))
        if controller != str(right.get("controller", "fixed")):
            raise ValueError("unmatched controller")
        end = round(DECISION_S * int(left["hz"]))
        if any(int(data.get("settle_steps", end)) != end for data in (left, right)):
            raise ValueError("unmatched settling duration")
        stop = np.searchsorted(left["time"], DECISION_S, side="right") if controller == "depth" else None
        if not np.array_equal(left["jaws"][:stop], right["jaws"][:stop]):
            raise ValueError("unmatched jaws")
    views = _views(*_geometry(left), *_geometry(right))
    pair = [frames(data, fps, speed, views=views, show_controller=controllers or settling,
                   settling=settling) for data in (left, right)]
    for a, b in zip(*pair, strict=True):
        image = Image.new("RGB", (WIDTH*2, HEIGHT))
        image.paste(a, (0, 0))
        image.paste(b, (WIDTH, 0))
        ImageDraw.Draw(image).line((WIDTH, 0, WIDTH, HEIGHT), fill="#c9d6e0", width=2)
        yield image


def render(source, output, *, fps=24, speed=1.0, compare=None, compare_controller=None,
           compare_settling=None):
    partners = [p for p in (compare, compare_controller, compare_settling) if p is not None]
    if len(partners) > 1:
        raise ValueError("choose either a solver, controller or settling comparison")
    output = Path(output)
    if output.suffix.lower() == ".mp4":
        encoder = ["-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    elif output.suffix.lower() == ".gif":
        encoder = ["-vf", "scale=720:-2,split[a][b];[a]palettegen=stats_mode=single[p];"
                   "[b][p]paletteuse=new=1:dither=bayer", "-loop", "0"]
    else:
        raise ValueError("output must be .mp4 or .gif")
    with np.load(source, allow_pickle=False) as data:
        if not partners:
            images = frames(data, fps, speed)
        else:
            with np.load(partners[0], allow_pickle=False) as other:
                images = comparison(dict(data), dict(other), fps, speed,
                                    controllers=compare_controller is not None,
                                    settling=compare_settling is not None)
        first = next(images)
        command = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", f"{first.width}x{first.height}", "-r", str(fps), "-i", "-", *encoder, str(output)]
        output.parent.mkdir(parents=True, exist_ok=True)
        with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
            proc.stdin.write(first.tobytes())
            for frame in images:
                proc.stdin.write(frame.tobytes())
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, command)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    pair = parser.add_mutually_exclusive_group()
    pair.add_argument("--compare", type=Path, help="second solver capture with identical jaw motion")
    pair.add_argument("--compare-controller", type=Path, help="second controller on the same start and solver")
    pair.add_argument("--compare-settling", type=Path, help="same drop and controller with different settling iterations")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--speed", type=float, default=1, help="playback rate, e.g. 0.25 for quarter speed")
    render(**vars(parser.parse_args()))
