"""CPU z-buffer replay of the pinned YAM visual meshes and recorded cloth."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
from itertools import product
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
import warp as wp

from .yam import station
from .render import _basis


@wp.kernel
def raster(tris: wp.array2d(dtype=wp.vec3), colors: wp.array(dtype=wp.vec3),
           depth: wp.array2d(dtype=float), pixels: wp.array2d(dtype=wp.vec3)):
    # Warp's CPU backend executes these triangles serially.
    i = wp.tid()
    a = tris[i, 0]
    b = tris[i, 1]
    c = tris[i, 2]
    u = b-a
    v = c-a
    n = wp.cross(u, v)
    if wp.abs(n[2]) < 0.00001:
        return
    light = 0.48 + 0.63*wp.abs(wp.dot(wp.normalize(n), wp.vec3(-0.4, -0.6, 0.69)))
    color = colors[i]*light
    for y in range(wp.max(0, int(wp.min(a[1], wp.min(b[1], c[1])))),
                   wp.min(depth.shape[0], 1+int(wp.max(a[1], wp.max(b[1], c[1]))))):
        for x in range(wp.max(0, int(wp.min(a[0], wp.min(b[0], c[0])))),
                       wp.min(depth.shape[1], 1+int(wp.max(a[0], wp.max(b[0], c[0]))))):
            dx = float(x)-a[0]
            dy = float(y)-a[1]
            s = (dx*v[1]-dy*v[0])/n[2]
            t = (dy*u[0]-dx*u[1])/n[2]
            if s >= -0.00001 and t >= -0.00001 and s+t <= 1.00001:
                z = a[2]+s*u[2]+t*v[2]
                if z > depth[y, x]:
                    depth[y, x] = z
                    pixels[y, x] = color


def geometry(m, d):
    for i in np.flatnonzero(m.geom_group != 3):
        mesh = m.geom_dataid[i]
        if mesh >= 0:
            v, f = m.mesh_vertadr[mesh], m.mesh_faceadr[mesh]
            vertices = m.mesh_vert[v:v+m.mesh_vertnum[mesh]]
            faces = m.mesh_face[f:f+m.mesh_facenum[mesh]]
        else:
            vertices = np.array(list(product((-1, 1), repeat=3)))*m.geom_size[i]
            faces = np.array([[0,1,3], [0,3,2], [4,5,7], [4,7,6], [0,1,5], [0,5,4],
                              [2,3,7], [2,7,6], [0,2,6], [0,6,4], [1,3,7], [1,7,5]])
        mat = m.geom_matid[i]
        color = m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[i]
        points = vertices @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i]
        yield points[faces], np.broadcast_to(color[:3]*255, (len(faces), 3))


def surfaces(m, d, xyz, faces, offsets):
    groups = list(geometry(m, d))
    palette = np.array([[239, 112, 50], [63, 128, 224], [150, 84, 189]])
    groups.append((xyz[faces], palette[np.searchsorted(offsets[1:], faces[:, 0], side="right")]))
    return tuple(map(np.vstack, zip(*groups)))


def view(m, d, xyz, faces, offsets, center, scale, angles, size):
    triangles, colors = surfaces(m, d, xyz, faces, offsets)
    width, height = size
    projected = (triangles-center) @ _basis(*angles)*scale + [width/2, height/2, 0.]
    rgb, _ = draw(projected, colors, size)
    return Image.fromarray(rgb)


def draw(projected, colors, size):
    width, height = size
    pixels = wp.full((height, width), wp.vec3(239., 242., 245.), dtype=wp.vec3, device="cpu")
    depth = wp.full((height, width), -1.e6, dtype=float, device="cpu")
    wp.launch(raster, dim=len(projected), inputs=[
        wp.array(projected, dtype=wp.vec3, device="cpu"),
        wp.array(colors, dtype=wp.vec3, device="cpu"), depth, pixels], device="cpu")
    return np.clip(pixels.numpy(), 0, 255).astype(np.uint8), depth.numpy().copy()


def render(path, output, fps=12):
    wp.init()
    m = station()
    d = mj.MjData(m)
    with np.load(path) as data:
        q, xyz, faces, offsets, time = (data[k] for k in ("qpos", "xyz", "faces", "offsets", "time"))
        stack = bool(data.get("isolated_stack", False))
        stage_ends = data["stage_ends"] if "stage_ends" in data else []
        stages = data.get("stages", [])
        pattern = str(data["pattern"]) if "pattern" in data else None
    spread = abs(q[0, 8]) > .1
    mixed = len(offsets) == 4
    command = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "1440x640", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "17",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", output]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as pipe:
        for i in np.searchsorted(time, np.arange(0., time[-1]-1.e-6, 1/fps)):
            d.qpos[:] = q[i]
            mj.mj_forward(m, d)
            def camera(center, scale, angles, size):
                return view(m, d, xyz[i], faces, offsets, center, scale, angles, size)
            image = Image.new("RGB", (1440, 640), "#182a37")
            image.paste(camera([0., 0., .22], 490., (37, -10), (900, 584)), (0, 56))
            target = d.site("Lgrasp_site").xpos.copy()
            target[2] = max(.085, target[2]-.025)
            index = np.searchsorted(stage_ends, i, side="right")
            name = stages[index] if index < len(stages) else ""
            if mixed and name in (
                    "finish_tuck", "tuck_edge", "square_stack", "nudge_edge", "short_nudge",
                    "fold_back", "fold_side", "roll_lip", "push_left", "align_back", "lift_lip",
                    "sweep_lip", "settle_stack"):
                detail = camera([.62, -.215, .055], 1090., (58, 8), (536, 584))
                label = "Recovery    /    Table edge"
            elif mixed and (name.endswith("_crease") or name in (
                    "stack", "deliver_panel", "high_stack", "bundle_stack", "torso_stack",
                    "centered_stack", "ridge_stack", "cross_stack", "grip_stack", "shoulder_stack",
                    "top_stack", "slide_bundle")):
                right = d.site("Rgrasp_site").xpos
                center = [np.clip(right[0]-.07, .035, .62), max(-.15, right[1]), .085]
                detail = camera(center, 1070., (60, -5), (536, 584))
                label = "Placement    /    Right hand"
            elif mixed and name == "expose_exit":
                detail = camera([-.62, -.15, .08], 1150., (76, 0), (536, 584))
                label = "Basket"
            elif mixed and index > 1 and name not in ("end_pull", "first_transfer", "high_transfer", "drape",
                                                      "leg_transfer", "gather_leg", "clamp_leg", "shirt_transfer", "sleeve_transfer"):
                detail = camera([.024, -.09, .07], 840., (65, 0), (536, 584))
                fold = name in ("fold_near", "fold_corners", "inset_corners", "stagger_corners",
                                "wide_corners", "draw_fold", "fold_leg", "lift_side", "fold_shirt", "seam_fold")
                label = "Fold    /    Shared work area" if fold else "Layout    /    Shared work area"
            elif mixed and time[i] > 2.:
                detail = camera(target, 1050., (43, -15), (536, 584))
                label = "Extraction    /    Linear 4310"
            elif mixed:
                detail = camera([-.62, -.15, .08], 1150., (76, 0), (536, 584))
                label = "Basket"
            elif stack:
                center = xyz[i, offsets[1]:].mean(axis=0)
                detail = camera(center, 1260., (53, -15), (536, 584))
                label = "Placement    /    Shorts on towel"
            elif spread or pattern:
                center = xyz[i].mean(axis=0)
                detail = camera(center, 920., (58, 0), (536, 584))
                label = pattern.capitalize() if pattern else "Towel"
            else:
                detail = camera(target, 1700., (22, -30), (536, 584))
                label = "Left hand    /    Linear 4310"
            image.paste(detail, (904, 56))
            draw = ImageDraw.Draw(image)
            draw.text((23, 15), f"Dual YAM    /    {time[i]:.2f} s", fill="white", font_size=22)
            if mixed and len(stages):
                draw.text((870, 15), f"{index+1:02d}    {name.replace('_', ' ')}",
                          fill="#9ee0de", font_size=22, anchor="ra")
            draw.text((924, 15), label, fill="white", font_size=22)
            pipe.stdin.write(image.tobytes())
    if pipe.returncode:
        raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("capture")
    parser.add_argument("video")
    args = parser.parse_args()
    render(args.capture, args.video)
