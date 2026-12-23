"""Ideal RGB-D observations. Depth is optical-axis distance in metres, zero for missing."""
from dataclasses import dataclass
import numpy as np

from .yam_render import surfaces, draw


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


def clip(tris, colors, near):
    """Split triangles at the near plane, including the large table faces."""
    visible = tris[:, :, 2] >= near
    full = visible.all(axis=1)
    out, rgb = [tris[full]], [colors[full]]
    for idx in np.flatnonzero(~full & visible.any(axis=1)):
        verts = []
        for a, b in zip(tris[idx, [-1, 0, 1]], tris[idx]):
            if (a[2] >= near) != (b[2] >= near):
                verts.append(a+(b-a)*((near-a[2])/(b[2]-a[2])))
            if b[2] >= near:
                verts.append(b)
        for k in range(2, len(verts)):
            out.append(np.array([[verts[0], verts[k-1], verts[k]]]))
            rgb.append(colors[idx:idx+1])
    return np.concatenate(out), np.concatenate(rgb)


def capture(scene, origin, rotation, focal, size, near=.02):
    """Optical coordinates point right, down and forward."""
    triangles, colors = scene
    cam = (triangles-origin) @ rotation
    cam, colors = clip(cam, colors, near)
    width, height = size
    k = np.diag([*focal, 1.])
    k[:2, 2] = [(width-1)/2, (height-1)/2]
    projected = cam @ k.T
    projected[:, :, :2] /= cam[:, :, 2:]
    projected[:, :, 2] = 1/cam[:, :, 2]
    rgb, inverse = draw(projected, colors, size)
    depth = np.divide(1., inverse, out=np.zeros_like(inverse), where=inverse > 0)
    extrinsic = np.eye(4)
    extrinsic[:3, :3], extrinsic[:3, 3] = rotation, origin
    return Camera(rgb, depth, k, extrinsic)


def cameras(m, d, xyz, faces, offsets):
    scene = surfaces(m, d, xyz, faces, offsets)
    overhead = capture(scene, np.array([0., 0., 1.45]), np.diag([1., -1., -1.]),
                       (960., 960.), (1280, 720))
    wrists = []
    for i in range(2):
        size = m.cam_resolution[i]
        focal = size*m.cam_intrinsic[i, :2]/m.cam_sensorsize[i]
        axes = d.cam_xmat[i].reshape(3, 3) @ np.diag([1., -1., -1.])
        wrists.append(capture(scene, d.cam_xpos[i], axes, focal, tuple(size)))
    return overhead, *wrists
