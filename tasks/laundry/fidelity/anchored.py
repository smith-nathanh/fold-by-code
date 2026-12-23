"""Experimental CPU NeDO rigid-cloth friction with elastic sticking and Coulomb return.

Uses the pinned newton-neural internals for contact geometry, normal load and filtering.
Optional area weighting modifies the rigid-soft normal response. No garment attachments or prescribed grasps.
"""
import numpy as np
import warp as wp
from newton_neural.nedo import SolverNeDO
from newton_neural._src.nedo.kernels import body_particle_contact
from newton_neural._src.nedo.vbd_access import SoftContactFilterData, soft_contact_force_enabled

wp.set_module_options({"enable_backward": False})


@wp.kernel
def anchored_force(
    law: int, dt: float, eps: float,
    q: wp.array[wp.vec3], prev: wp.array[wp.vec3], radii: wp.array[float],
    count: wp.array[int], filters: SoftContactFilterData,
    vertices: wp.array[wp.vec3i], weights: wp.array[wp.vec3], shapes: wp.array[int],
    points: wp.array[wp.vec3], velocity: wp.array[wp.vec3], normals: wp.array[wp.vec3],
    ke: float, kd: float, mu: float, stiffness: wp.array[float],
    damping: wp.array[float], friction: wp.array[float], margins: wp.array[float],
    bodies: wp.array[int], pose: wp.array[wp.transform], last: wp.array[wp.transform],
    com: wp.array[wp.vec3], old: wp.array[wp.vec3], history_out: wp.array[wp.vec3],
    arm_shift: wp.array[float], factor: wp.array[float], forces: wp.array[wp.vec3], reactions: wp.array[wp.spatial_vector], write_wrench: int,
):
    i = wp.tid()
    if i >= count[0] or factor[i] <= 0. or not soft_contact_force_enabled(i, filters):
        return
    # Geometric material mixing with zero cloth friction leaves the normal contribution.
    active, normal_force, body, arm = body_particle_contact(
        i, law, dt, eps, q, prev, radii, vertices, weights, shapes, points, velocity, normals,
        ke, kd, 0.0, stiffness, damping, friction, margins, bodies, pose, last, com)
    if not active:
        return
    ids = vertices[i]
    w = weights[i]
    if ids[1] < 0:
        w = wp.vec3(1., 0., 0.)
    # Transport the stored elastic offset in the shape's frame. Evaluate the
    # same material point at both ends of this tick, even when barycentrics change.
    now = wp.transform_identity()
    before = wp.transform_identity()
    if body >= 0:
        now = pose[body]
        before = last[body]
    x = wp.vec3(0.)
    start = wp.vec3(0.)
    for j in range(3):
        if ids[j] >= 0:
            x += w[j]*q[ids[j]]
            start += w[j]*prev[ids[j]]
    local = wp.transform_point(wp.transform_inverse(before), start)
    delta = x-wp.transform_point(now, local-old[i]+dt*velocity[i])
    n = normals[i]
    shear = delta-wp.dot(n, delta)*n
    shape = shapes[i]
    normal_force *= factor[i]
    load = wp.length(normal_force)
    # Three times the secant stiffness for the cubic normal penalty.
    band = radii[ids[0]]+margins[shape]
    kt = 3.*wp.sqrt(factor[i]*0.5*(ke+stiffness[shape])*load/band)
    limit = wp.sqrt(mu*friction[shape])*load
    if kt*wp.length(shear) > limit:
        shear = (limit/kt)*wp.normalize(shear)
    force = normal_force-kt*shear
    if write_wrench == 1:
        history_out[i] = wp.transform_vector(wp.transform_inverse(now), shear)
        arm += arm_shift[i]*n
        reactions[i] = wp.spatial_vector(-force, wp.cross(arm, -force))
    else:
        for j in range(3):
            if ids[j] >= 0:
                wp.atomic_add(forces, ids[j], w[j]*force)


def vertex_area(vertices, faces):
    a, b, c = vertices[faces].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b-a, c-a), axis=1)*.5
    return np.bincount(faces.ravel(), weights=np.repeat(area/3, 3), minlength=len(vertices))


def contact_area(areas, keys, weights):
    """Partition each vertex's rest area across its contacts with one shape.

    A uniform pressure integrates to the same normal load on a fully covered
    patch after remeshing. Opposite pads have independent contact surfaces.
    """
    ids = keys[:, 1:]
    w = np.where(ids >= 0, weights, 0.)
    groups = keys[:, :1]*len(areas)+np.maximum(ids, 0)
    _, inverse = np.unique(groups.ravel(), return_inverse=True)
    total = np.bincount(inverse, weights=w.ravel())[inverse].reshape(w.shape)
    return np.sum(np.divide(w*areas[ids], total, out=np.zeros_like(total), where=total>0), axis=1)


class AnchoredNeDO(SolverNeDO):
    """CPU only. Active records are matched by rigid shape and material simplex."""
    def __init__(self, model, *, area_weighted=False, pad_onset=None, all_sides=False, intercloth=False, **kwargs):
        if model.device.is_cuda or not kwargs.get("integrate_with_external_rigid_solver"):
            raise ValueError("anchored prototype requires CPU and external rigid integration")
        self.layers = None
        self.history = {}
        self.keys = None
        super().__init__(model, **kwargs)
        self.old = wp.zeros(8192, dtype=wp.vec3, device="cpu")
        self.new = wp.zeros_like(self.old)
        self.factor = wp.ones(8192, dtype=float, device="cpu")
        self.arm_shift = wp.zeros_like(self.factor)
        self.footprint = None
        if pad_onset is not None:
            from .footprint import Footprint
            self.footprint = Footprint(model, pad_onset, len(self.factor), all_sides)
        self.area = (vertex_area(model.particle_q.numpy(), model.tri_indices.numpy().reshape(-1, 3))
                     if area_weighted else None)

        if intercloth:
            from .intercloth import Intercloth
            self.layers = Intercloth(model, self.area)

    def reset(self, *args, **kwargs):
        if self.layers:
            self.layers.history.zero_()
        self.history.clear()
        self.keys = None
        super().reset(*args, **kwargs)

    def _contact(self, a, b, contacts, dt, output=None):
        if contacts is None or not contacts.soft_contact_max:
            if output is not None:
                self.history.clear()
                self.keys = None
            return
        n = int(contacts.soft_contact_count.numpy()[0])
        if n >= min(len(self.old), contacts.soft_contact_max):
            raise RuntimeError("anchored contact capacity exceeded")
        if not n:
            if output is not None:
                self.history.clear()
                self.keys = None
            return
        keys = np.column_stack((contacts.soft_contact_shape.numpy()[:n],
                                contacts.soft_contact_indices.numpy()[:n]))
        inputs = self._soft_contact_inputs(a, b, contacts, dt)
        if self.keys is None or not np.array_equal(self.keys, keys):
            self.keys = keys
            if self.area is not None:
                weights = contacts.soft_contact_barycentric.numpy()[:n]
                # Reference transverse modulus 20 kPa over 1 mm. Retain NeDO's
                # cubic normal law, scaling its secant stiffness by patch area.
                self.factor.numpy()[:n] = contact_area(self.area, keys, weights)*20e6/1400.
                if self.footprint:
                    self.footprint.update(inputs, keys, self.factor.numpy(), self.arm_shift.numpy())
            shear = self.old.numpy()
            for i, key in enumerate(keys):
                shear[i] = self.history.get(tuple(key), 0.)
        if self.footprint:
            self.footprint.apply(inputs)
        exporting = output is not None
        if exporting:
            self.new.zero_()
        wp.launch(anchored_force, dim=n, device="cpu",
                  inputs=[*inputs,
                          self.old, self.new, self.arm_shift, self.factor, self.particle_forces, output, int(exporting)])
        if exporting:
            offsets = self.new.numpy()
            self.history = {tuple(keys[i]): offsets[i].copy() for i in
                            np.flatnonzero(np.any(offsets[:n] != 0, axis=1))}
            self.keys = None

    def _evaluate_contact_forces(self, state_in, state_out, contacts, dt):
        if self.layers:
            self.layers.evaluate(self, state_in, dt)
        else:
            super()._evaluate_contact_forces(state_in, state_out, None, dt)
        self._contact(state_in, state_out, contacts, dt)

    def _export_contact_forces(self, state_in, state_out, contacts, dt, contact_f):
        if self.layers:
            self.layers.evaluate(self, state_in, dt, update=True)
        contact_f.zero_()
        self._contact(state_in, state_out, contacts, dt, contact_f[contacts.rigid_contact_max:])
