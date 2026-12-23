"""CPU co-simulation of MuJoCo YAM dynamics and Newton cloth."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import mujoco as mj
import newton
import numpy as np
import warp as wp

from .yam_vbd import pose, inertia_tensor
from .yam import station, PICK, PARK
from .yam_motion import Arms, interpolate
from .scene import garments
from .fidelity.backend import add_panel, build


class Cloth:
    """Exchange actual link poses and reaction wrenches at each physics tick."""

    def __init__(self, arms, meshes, detection_gap=.007, *, backend='vbd', epsilon=.01, iterations=8):
        wp.init()
        wp.set_device("cpu")
        m, d = arms.m, arms.d
        b = newton.ModelBuilder()
        b.rigid_gap = .0005
        for i in range(1, m.nbody):
            b.add_body(xform=pose(d.xpos[i], d.xquat[i]), is_kinematic=True,
                       com=wp.vec3(*m.body_ipos[i]), mass=float(m.body_mass[i]),
                       inertia=wp.mat33(*inertia_tensor(m, i).flatten()),
                       lock_inertia=True, label=m.body(i).name)
        for i in np.flatnonzero(m.geom_contype):
            body = m.geom_bodyid[i]
            args = dict(body=int(body)-1, xform=pose(m.geom_pos[i], m.geom_quat[i]),
                        cfg=b.ShapeConfig(has_shape_collision=False, mu=m.geom_friction[i, 0] if body else .45,
                                          ke=1400., kd=0.))
            x, y, z = m.geom_size[i]
            if m.geom_type[i] == mj.mjtGeom.mjGEOM_BOX:
                b.add_shape_box(**args, hx=x, hy=y, hz=z)
            elif m.geom_type[i] == mj.mjtGeom.mjGEOM_CAPSULE:
                b.add_shape_capsule(**args, radius=x, half_height=y)
            else:
                raise ValueError(m.geom(i).name)
        points, rest, triangles = [], [], []
        self.offsets = [0]
        for vertices, faces, xyz in meshes:
            add_panel(b, vertices, faces)
            points.append(xyz)
            rest.append(vertices)
            triangles.append(faces+self.offsets[-1])
            self.offsets.append(self.offsets[-1]+len(vertices))
        self.rest = np.vstack(rest)
        self.faces = np.vstack(triangles)
        model, self.solver = build(b, backend, iterations, epsilon=epsilon, detection_gap=detection_gap)
        self.particle_mass = model.particle_mass.numpy().copy()
        self.bodies = model.shape_body.numpy()+1
        self.state, self.out, self.control = model.state(), model.state(), model.control()
        self.solver.reset(self.state)
        self.initial = np.vstack(points).copy()
        self.state.particle_q.assign(self.initial)
        self.solver.rebuild_bvh(self.state)
        self.obs = self.solver.observables([self.solver.ObservableKind.CONTACT_F])

    def step(self, arms):
        d = arms.d
        self.state.clear_forces()
        poses = self.out.body_q.numpy()
        poses[:, :3] = d.xpos[1:]
        poses[:, 3:] = d.xquat[1:, [1, 2, 3, 0]]
        self.solver.step(self.state, self.out, self.control, None, arms.dt, observables=self.obs)
        self.state, self.out = self.out, self.state
        contacts = self.solver.contacts
        n = int(contacts.soft_contact_count.numpy()[0])
        if n >= contacts.soft_contact_max:
            raise RuntimeError("soft contact overflow")
        indices = self.bodies[contacts.soft_contact_shape.numpy()[:n]]
        start = contacts.rigid_contact_max
        wrench = self.obs.contact_f.numpy()[start:start+n]
        d.xfrc_applied.fill(0.)
        moving = indices > 0
        np.add.at(d.xfrc_applied, indices[moving], wrench[moving])
        xyz = self.state.particle_q.numpy()
        if not np.isfinite(d.xfrc_applied).all() or not (abs(xyz).max() < 2.):
            raise FloatingPointError(f"invalid coupling at {d.time}")
        return xyz.copy()


def shirts(count=1):
    for rest, faces, xyz in list(garments())[-count:]:
        yield rest, faces, xyz + np.array([-.62, -.15, .01], np.float32)


def schedule(count, close):
    """Open-loop fixture test for a known crease. No mesh queries."""
    def frame(t, x, y, z, gap):
        yaw = np.arctan2(-.35-x, y+.30)
        return t, [[x, y, z, gap, yaw], [*PARK, .095, 0.]]
    g = .012 if close else .095
    pickup = .033 if count == 1 else .047
    keys = [frame(0., -.62, -.15, .18, .095), frame(.8, -.62, -.15, pickup, .095),
            frame(1.5, -.62, -.15, pickup, g)]
    if count == 1:
        return keys + [frame(2.6, -.62, -.15, .21, g), frame(3., -.62, -.15, .21, g),
                       frame(3.6, -.62, -.15, .21, .095), frame(4., -.62, -.15, .21, .095)]
    return keys + [frame(3., -.62, -.15, .34, g), frame(3.3, -.62, -.15, .34, g),
                   frame(5.6, -.12, -.07, .34, g), frame(7., -.12, -.07, .08, g),
                   frame(7.6, -.12, -.07, .08, .095), frame(8.4, -.12, -.07, .2, .095)]


def pilot(close=True, count=1, iterations=32):
    return execute(schedule(count, close), shirts(count), iterations)


class Episode:
    """One persistent station. Only observe() and Cartesian actions cross the policy boundary."""

    def __init__(self, start, meshes, iterations=32, *, detection_gap=.007, backend="vbd",
                 epsilon=.01, warmup_iterations=8, physics_hz=500):
        if iterations < 1:
            raise ValueError("iterations must be positive")
        self.iterations = iterations
        self.backend, self.epsilon = backend, epsilon
        self.warmup_iterations = warmup_iterations
        self.command = np.asarray(start, dtype=float).copy()
        if physics_hz not in (500, 1000, 2000):
            raise ValueError("unsupported station frequency")
        model = station()
        model.opt.timestep = 1/physics_hz
        self.physics_hz = physics_hz
        self.arms = Arms(model, self.command)
        self.cloth = Cloth(self.arms, meshes, detection_gap, backend=backend,
                           epsilon=epsilon, iterations=warmup_iterations)
        self.frames = []

    def observe(self):
        from .yam_camera import cameras
        d, cloth = self.arms.d, self.cloth
        views = cameras(self.arms.m, d, cloth.state.particle_q.numpy(), cloth.faces, cloth.offsets)
        return dict(time=d.time, cameras=views, qpos=d.qpos.copy(), qvel=d.qvel.copy(),
                    command=self.command.copy())

    def move(self, duration, target):
        target = np.asarray(target, dtype=float)
        if target.shape != (2, 5) or not np.isfinite(target).all():
            raise ValueError("provide two finite xyz, opening and wrist angle targets")
        dt = self.arms.dt
        if not np.isfinite(duration) or duration < dt or abs(round(duration/dt)*dt-duration) > 1e-8:
            raise ValueError("duration must be a positive integral number of physics steps")
        path = list(interpolate([(0., self.command), (duration, target)], dt))
        # Reject unreachable segments before moving either arm.
        for cmd in path:
            self.arms.targets(cmd)
        for cmd in path:
            self._step(cmd)

    def _step(self, cmd):
        arms, cloth = self.arms, self.cloth
        d = arms.d
        cloth.solver.iterations = self.iterations if d.time >= .55 else self.warmup_iterations
        arms.step(cmd)
        xyz = cloth.step(arms)
        self.command = cmd.copy()
        info = cloth.solver.trimesh_collision_info
        peak = [info.vertex_colliding_triangles_count.numpy().max(),
                info.edge_colliding_edges_count.numpy().max()]
        self.frames.append((d.time, d.qpos.copy(), d.ctrl.copy(), xyz, d.xfrc_applied.copy(),
                            cmd, d.site("Lgrasp_site").xpos.copy(), peak, d.ncon,
                            d.site("Rgrasp_site").xpos.copy(), d.qvel.copy(), d.actuator_force.copy()))
        if len(self.frames) % 100 == 0:
            print(round(d.time, 2), "z ranges", [(round(float(p[:, 2].min()), 4),
                  round(float(p[:, 2].max()), 4)) for p in np.split(xyz, cloth.offsets[1:-1])],
                  "gap", round(d.qpos[6:8].sum(), 5), "right gap", round(d.qpos[14:16].sum(), 5), "peak N", round(abs(d.xfrc_applied).max(), 3),
                  flush=True)

    fields = ("time", "qpos", "ctrl", "xyz", "wrench", "command", "site", "peak", "rigid_contacts",
                  "right_site", "qvel", "actuator_force")

    def recording(self):
        a = self.arms
        spec = mj.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mj.mj_stateSize(a.m, spec))
        mj.mj_getState(a.m, a.d, state, spec)
        return dict(zip(self.fields, map(np.asarray, zip(*self.frames)), strict=True),
                    backend=self.backend, epsilon=self.epsilon, warmup_iterations=self.warmup_iterations,
                    physics_hz=self.physics_hz,
                    detection_gap=self.cloth.solver.particle_self_contact_gap,
                    initial=self.cloth.initial, integration=state, particle_velocity=self.cloth.state.particle_qd.numpy().copy(),
                    rest=self.cloth.rest, particle_mass=self.cloth.particle_mass.copy(),
                    faces=self.cloth.faces, iterations=self.iterations, offsets=np.array(self.cloth.offsets))


    @classmethod
    def resume(cls, recording, *, allow_legacy=False):
        """Branch from a captured station tick, preserving history and velocities."""
        if str(recording.get("backend", "vbd")) != "vbd":
            raise ValueError("NeDO optimizer history is not checkpointed. Replay from the initial drop.")
        if "integration" not in recording and not allow_legacy:
            raise ValueError("legacy recording lacks integration state")
        arrays = {key: recording[key] for key in cls.fields}
        offsets, rest, faces = (recording[k] for k in ("offsets", "rest", "faces"))
        xyz = arrays["xyz"]
        initial = recording["initial"] if "initial" in recording else xyz[-1]
        meshes = [(rest[i:j], faces[(faces[:, 0] >= i) & (faces[:, 0] < j)]-i, initial[i:j])
                  for i, j in zip(offsets[:-1], offsets[1:])]
        episode = cls(arrays["command"][-1], meshes, int(recording["iterations"]),
                      detection_gap=float(recording.get("detection_gap", .007)),
                      epsilon=float(recording.get("epsilon", .01)),
                      warmup_iterations=int(recording.get("warmup_iterations", 8)),
                      physics_hz=int(recording.get("physics_hz", 500)))
        if "particle_mass" in recording and not np.array_equal(
                recording["particle_mass"], episode.cloth.particle_mass):
            raise ValueError("checkpoint particle masses differ from the reconstructed model")
        episode.frames = list(zip(*arrays.values(), strict=True))
        a, c = episode.arms, episode.cloth
        d = a.d
        if "integration" in recording:
            mj.mj_setState(a.m, d, recording["integration"], mj.mjtState.mjSTATE_INTEGRATION)
            velocity = recording["particle_velocity"]
        else:
            # Legacy rollouts predate warm-start capture. Use for exploration only.
            d.time = arrays["time"][-1]
            d.qpos[:] = arrays["qpos"][-1]
            d.qvel[:] = arrays["qvel"][-1]
            d.ctrl[:] = arrays["ctrl"][-1]
            d.xfrc_applied[:] = arrays["wrench"][-1]
            velocity = (xyz[-1]-xyz[-2])/a.dt
        mj.mj_forward(a.m, d)
        poses = c.state.body_q.numpy()
        poses[:, :3] = d.xpos[1:]
        poses[:, 3:] = d.xquat[1:, [1, 2, 3, 0]]
        c.state.particle_q.assign(xyz[-1])
        c.state.particle_qd.assign(velocity)
        if (d.time != arrays["time"][-1] or not np.array_equal(d.qpos, arrays["qpos"][-1])
                or not np.array_equal(d.qvel, arrays["qvel"][-1])
                or not np.array_equal(d.xfrc_applied, arrays["wrench"][-1])):
            raise ValueError("checkpoint does not match final recorded tick")
        return episode


def execute(keys, meshes, iterations):
    episode = Episode(keys[0][1], meshes, iterations)
    for (t0, _), (t1, target) in zip(keys, keys[1:]):
        episode.move(t1-t0, target)
    return episode.recording()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("--count", type=int, choices=(1, 2), default=1)
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--iterations", type=int, default=32)
    args = parser.parse_args()
    np.savez(args.output, **pilot(not args.open, args.count, args.iterations))
