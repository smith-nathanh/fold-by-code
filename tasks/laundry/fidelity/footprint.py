"""Project cloth triangles onto the two broad faces of a YAM pad."""
import numpy as np
import warp as wp

HALF = (.0072, .0017, .0082)
# Engineering assumptions for the pad and fabric in series. The collision
# search radius is independent of both pressure and contact onset.
PRESSURE_PA = 20_000.
COMPRESSION_M = .001


def patch(triangle, half=HALF):
    """Exact projected area and barycentric centroid, clipped in pad X/Z."""
    # Each tuple carries two barycentric coordinates through planar clipping.
    poly = [(float(v[0]), float(v[2]), float(i == 0), float(i == 1))
            for i, v in enumerate(triangle)]
    for axis, limit in ((0, half[0]), (1, half[2])):
        for sign in (1., -1.):
            if len(poly) < 3:
                return 0., None
            prev = poly[-1]
            d = limit-sign*prev[axis]
            out = []
            for point in poly:
                e = limit-sign*point[axis]
                if (d < 0) != (e < 0):
                    t = d/(d-e)
                    out.append(tuple(a+t*(b-a) for a, b in zip(prev, point)))
                if e >= 0:
                    out.append(point)
                prev, d = point, e
            poly = out
    if len(poly) < 3:
        return 0., None
    a = poly[0]
    total = u = v = 0.
    for b, c in zip(poly[1:], poly[2:]):
        area = abs((b[0]-a[0])*(c[1]-a[1])-(c[0]-a[0])*(b[1]-a[1]))*.5
        total += area
        u += area*(a[2]+b[2]+c[2])/3
        v += area*(a[3]+b[3]+c[3])/3
    if total < 1.e-14:
        return 0., None
    return total, (u/total, v/total, 1.-(u+v)/total)


def rotation(q):
    x, y, z, w = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


class Footprint:
    """One quadrature point per overlapping triangle. Retain edge-on collisions."""
    def __init__(self, model, onset, capacity, all_sides):
        self.all_sides = all_sides
        self.onset = onset
        scale = model.shape_scale.numpy()
        self.pads = np.all(np.isclose(scale, HALF, atol=1.e-7), axis=1)
        self.offsets = model.shape_transform.numpy().copy()
        self.bodies = model.shape_body.numpy().copy()
        self.radius = float(model.particle_radius.numpy()[0])
        if not 0 < onset <= self.radius+1.e-8:
            raise ValueError("pad onset must lie within the detection radius")
        self.buffers = {i:wp.zeros(capacity, dtype=wp.vec3, device="cpu") for i in (9, 11, 13)}
        self.active = False

    def update(self, inputs, keys, factor, arm_shift):
        arm_shift[:len(keys)] = 0.
        selected = self.pads[keys[:, 0]]
        self.active = bool(selected.any())
        if not self.active:
            return
        n = len(keys)
        for i, array in self.buffers.items():
            array.numpy()[:n] = inputs[i].numpy()[:n]
        weights, points, normals = (a.numpy() for a in self.buffers.values())
        xyz = inputs[3].numpy()
        poses = inputs[22].numpy()
        for shape in np.unique(keys[selected, 0]):
            body = self.bodies[shape]
            if body < 0:
                raise ValueError("pad requires a moving body")
            pose = poses[body]
            offset = self.offsets[shape]
            body_rot, shape_rot = rotation(pose[3:]), rotation(offset[3:])
            rot = body_rot @ shape_rot
            ids = np.flatnonzero(keys[:, 0] == shape)
            if self.all_sides:
                # Evaluate the pressure on an inset plane even at edges and
                # corners. Restore the true moment arm when exporting torque.
                arm_shift[ids] = self.radius-self.onset
                points[ids] -= (self.radius-self.onset)*(normals[ids] @ body_rot)
            # Eliminate duplicate vertex/edge records on the squeeze faces.
            # Keep Newton's ordinary contact treatment on the narrow sides.
            directions = normals[ids] @ rot[:, 1]
            ids = ids[np.abs(directions) >= .70710678]
            factor[ids] = 0.
            faces = ids[keys[ids, 3] >= 0]
            local = ((xyz[keys[faces, 1:]]-pose[:3]) @ body_rot-offset[:3]) @ shape_rot
            for i, triangle in zip(faces, local):
                area, bary = patch(triangle)
                if not area:
                    continue
                sign = 1. if normals[i] @ rot[:, 1] > 0 else -1.
                centre = bary @ triangle
                # Shift the virtual contact plane so p = onset - face distance.
                centre[1] = sign*(HALF[1]+self.onset-self.radius)
                weights[i] = bary
                points[i] = offset[:3]+shape_rot @ centre
                normals[i] = sign*rot[:, 1]
                # NeDO cubic law k*p^2/r. Integrate pressure over clipped area.
                factor[i] = area*PRESSURE_PA*self.radius/(1400.*COMPRESSION_M**2)

    def apply(self, inputs):
        if self.active:
            for i, array in self.buffers.items():
                inputs[i] = array
