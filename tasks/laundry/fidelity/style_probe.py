"""Stock Newton 1.8 Style3D probes. Instrumentation never modifies solver forces."""
import numpy as np
import newton
import warp as wp
from newton._src.solvers.vbd.rigid_vbd_kernels import evaluate_body_particle_contact

from .fixtures import Rig


@wp.kernel
def reactions(dt: float, prev: wp.array[wp.vec3], q: wp.array[wp.vec3],
              ke: float, kd: float, mu: float, eps: float, radius: wp.array[float],
              particles: wp.array[int], friction: wp.array[float], bodies: wp.array[int],
              pose: wp.array[wp.transform], old: wp.array[wp.transform],
              velocity: wp.array[wp.spatial_vector], com: wp.array[wp.vec3],
              shapes: wp.array[int], points: wp.array[wp.vec3], speeds: wp.array[wp.vec3],
              normals: wp.array[wp.vec3], margin: wp.array[float], loads: wp.array[wp.vec3]):
    # The solver lacks CONTACT_F. Re-evaluate its own particle contact function
    # at the accepted iterate and sum the opposite reactions per rigid shape.
    i = wp.tid()
    v = particles[i]
    f, h = evaluate_body_particle_contact(v, q[v], prev[v], i, ke, kd, mu, eps, radius,
                                         friction, bodies, pose, old, velocity, com,
                                         shapes, points, speeds, normals, margin, dt)
    wp.atomic_add(loads, shapes[i], -f)


class StyleRig(Rig):
    def __init__(self, cfg):
        super().__init__(cfg)
        newton.solvers.SolverStyle3D.register_custom_attributes(self.b)

    def panel(self, vertices, faces):
        # Flat fixtures only. Recover UVs by dropping the constant coordinate.
        uv = np.delete(vertices, np.ptp(vertices, axis=0).argmin(), axis=1)
        if np.linalg.det(uv[faces[0, 1:]]-uv[faces[0, 0]]) < 0:
            uv[:, 1] *= -1
        indices = faces.flatten().tolist()
        newton.solvers.style3d.add_cloth_mesh(
            self.b, pos=wp.vec3(), rot=wp.quat_identity(), vel=wp.vec3(),
            vertices=vertices.tolist(), indices=indices, panel_verts=uv.tolist(),
            panel_indices=indices, density=self.cfg.density, particle_radius=self.cfg.radius,
            tri_aniso_ke=wp.vec3(80., 80., 80.), edge_aniso_ke=wp.vec3(.00025, .00025, .00025),
            tri_ka=100., tri_kd=.0002, edge_kd=.00001)

    def start(self):
        from time import perf_counter
        self.m = m = self.b.finalize(device="cpu")
        m.soft_contact_ke, m.soft_contact_kd, m.soft_contact_mu = 1400., 0., .8
        self.mass = m.particle_mass.numpy().astype(float)
        self.support = np.flatnonzero(m.particle_flags.numpy() == 0)
        # Native inactive nodes have zero collision diagonal in Newton 1.8.
        # Give them finite inertia during each solve and constrain them again
        # at the boundary. This approximates a supported fabric bed.
        m.particle_flags.numpy()[self.support] = 1
        self.anchor = m.particle_q.numpy()[self.support].copy()
        cls = newton.solvers.SolverStyle3D
        self.s = cls(m, config=cls.Config(iterations=self.cfg.iterations))
        self.s.collision.radius = self.cfg.radius/2
        self.s.collision.rebuild_bvh(m.particle_q)
        self.state, self.out, self.control = m.state(), m.state(), m.control()
        self.pipeline = newton.CollisionPipeline(m, soft_contact_gap=.005, soft_contact_max=8192)
        self.contacts = self.pipeline.contacts()
        self.loads = wp.zeros(len(self.boxes), dtype=wp.vec3, device="cpu")
        self.buffer = wp.zeros_like(m.particle_q)
        self.steps = 0
        self.started = perf_counter()

    def tick(self):
        self.state.clear_forces()
        if self.boxes:
            self.out.body_q.numpy()[:, :3] = self.boxes
        self.pipeline.collide(self.state, self.contacts)
        self.s.step(self.state, self.out, self.control, self.contacts, 1/self.cfg.hz)
        self.state, self.out = self.out, self.state
        self.state.particle_q.numpy()[self.support] = self.anchor
        self.state.particle_qd.numpy()[self.support] = 0.
        self.steps += 1
        x = self.state.particle_q.numpy()
        if not np.isfinite(x).all() or abs(x).max() > 2:
            raise FloatingPointError("unstable cloth")
        return x

    def force(self):
        m, c = self.m, self.contacts
        self.loads.zero_()
        n = int(c.soft_contact_count.numpy()[0])
        if n > self.s.collision.body_contact_max or n >= c.soft_contact_max:
            raise RuntimeError("Style3D contact capacity exceeded")
        if n:
            wp.launch(reactions, dim=n, device="cpu", inputs=[
                1/self.cfg.hz, self.s.x_prev, self.state.particle_q, m.soft_contact_ke, m.soft_contact_kd,
                m.soft_contact_mu, self.s.collision.friction_epsilon, m.particle_radius,
                c.soft_contact_particle, m.shape_material_mu, m.shape_body, self.state.body_q,
                self.out.body_q, m.body_qd, m.body_com, c.soft_contact_shape, c.soft_contact_body_pos,
                c.soft_contact_body_vel, c.soft_contact_normal, m.shape_margin, self.loads])
        return self.loads.numpy().astype(float)

    def internal_force(self):
        self.buffer.zero_()
        dt = 1/self.cfg.hz
        self.s.collision.frame_begin(self.state.particle_q, self.state.particle_qd, dt)
        self.s.collision.accumulate_contact_force(dt, 0, self.state, self.out, self.contacts,
                                                self.buffer, self.s.x_prev, self.s.static_A_diags)
        return self.buffer.numpy().astype(float)
