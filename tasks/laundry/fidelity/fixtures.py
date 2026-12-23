"""Small physical tests using the station's cloth model and external-rigid API."""
from dataclasses import dataclass
from time import perf_counter

from .backend import PAD_ONSET, add_panel, build
import newton
import numpy as np
import warp as wp

G = 9.81


@dataclass(frozen=True)
class Setting:
    backend: str = "vbd"
    iterations: int = 8
    hz: int = 500
    mesh_mm: int = 20
    epsilon: float = .01
    density: float = .20
    radius: float = .005

    def __post_init__(self):
        if self.mesh_mm not in (10, 20) or self.hz not in (500, 1000, 2000):
            raise ValueError("unsupported mesh or timestep")
        if self.density <= 0 or self.radius <= 0:
            raise ValueError("positive density and radius required")


def grid(mm, width=120, length=120):
    cols, rows = width//mm+1, length//mm+1
    x, y = np.meshgrid(np.linspace(-width/2, width/2, cols),
                       np.linspace(0., length, rows))
    points = np.stack([x, y, np.zeros_like(x)], axis=-1).reshape(-1, 3)/1000
    a = np.arange(rows*cols).reshape(rows, cols)[:-1, :-1].ravel()
    faces = np.vstack([np.column_stack([a, a+1, a+cols]),
                       np.column_stack([a+1, a+cols+1, a+cols])])
    return points.astype(np.float32), faces.astype(np.int32)


class Rig:
    def __init__(self, cfg):
        wp.init()
        wp.set_device("cpu")
        self.cfg = cfg
        self.b = newton.ModelBuilder()
        self.b.rigid_gap = .0005
        self.boxes = []

    def box(self, pos, half, mu):
        i = self.b.add_body(xform=wp.transform(wp.vec3(*pos), wp.quat_identity()),
                            is_kinematic=True, mass=1.)
        self.b.add_shape_box(body=i, hx=half[0], hy=half[1], hz=half[2],
                             cfg=self.b.ShapeConfig(has_shape_collision=False, mu=mu,
                                                    ke=1400., kd=0.))
        self.boxes.append(pos)

    def panel(self, vertices, faces, **material):
        add_panel(self.b, vertices, faces, density=self.cfg.density, radius=self.cfg.radius,
                  **material)

    def start(self):
        c = self.cfg
        m, self.s = build(self.b, c.backend, c.iterations, epsilon=c.epsilon, radius=c.radius)
        self.m = m
        self.mass = m.particle_mass.numpy().astype(float)
        self.state, self.out, self.control = m.state(), m.state(), m.control()
        self.s.reset(self.state)
        self.s.rebuild_bvh(self.state)
        self.obs = self.s.observables([self.s.ObservableKind.CONTACT_F])
        self.started = perf_counter()
        self.steps = 0

    def tick(self):
        self.state.clear_forces()
        if self.boxes:
            self.out.body_q.numpy()[:, :3] = self.boxes
        self.s.step(self.state, self.out, self.control, None, 1/self.cfg.hz, observables=self.obs)
        self.state, self.out = self.out, self.state
        self.steps += 1
        contacts = self.s.contacts
        n = int(contacts.soft_contact_count.numpy()[0])
        info = self.s.trimesh_collision_info
        if (n >= contacts.soft_contact_max or info.vertex_colliding_triangles_count.numpy().max() >= 96
                or info.edge_colliding_edges_count.numpy().max() >= 128):
            raise RuntimeError("contact capacity exceeded")
        q = self.state.particle_q.numpy()
        if not np.isfinite(q).all() or abs(q).max() > 2:
            raise FloatingPointError("unstable cloth")
        return q

    def force(self):
        contacts = self.s.contacts
        n = int(contacts.soft_contact_count.numpy()[0])
        start = contacts.rigid_contact_max
        force = np.zeros((len(self.boxes), 3))
        np.add.at(force, contacts.soft_contact_shape.numpy()[:n],
                  self.obs.contact_f.numpy()[start:start+n, :3])
        return force

    def timing(self):
        return dict(ticks=self.steps, sim_s=self.steps/self.cfg.hz,
                    wall_s=perf_counter()-self.started)


def slide(c, ratio, ramp=False):
    """A lateral acceleration on a level plate. No assumed pad normal force."""
    rig = Rig(c)
    rig.box([0, 0, -.01], [.6, .2, .01], .45)
    rest, faces = grid(c.mesh_mm)
    rest += [0, -.06, c.radius]
    rig.panel(rest, faces)
    rig.start()
    mu = np.sqrt(.45*.8)  # geometric mean in Newton's rigid-soft contact kernel
    for _ in range(c.hz//10):
        rig.tick()
    before = rig.state.particle_q.numpy().copy()
    if ramp:
        if not 0 < ratio < 1:
            raise ValueError("ramp test is static only")
        for load in np.linspace(0., ratio, c.hz//10):
            rig.m.gravity.numpy()[:] = [load*mu*G, 0., -G]
            rig.tick()
        for _ in range(c.hz//10):
            rig.tick()
        before = rig.state.particle_q.numpy().copy()
    rig.m.gravity.numpy()[:] = [ratio*mu*G, 0., -G]
    n = round(.30*c.hz)
    normal = []
    for _ in range(n):
        x = rig.tick()
        normal.append(-rig.force()[0, 2])
    seconds = n/c.hz
    speed = np.average(rig.state.particle_qd.numpy()[:, 0], weights=rig.mass)
    displacement = np.average(x[:, 0]-before[:, 0], weights=rig.mass)
    theory = max(0., ratio-1)*mu*G*seconds
    observed = abs(displacement/seconds) if ratio < 1 else speed
    error = abs(observed-theory)
    return dict(**rig.timing(), ratio=ratio, expected_mm_s=1000*theory,
                observed_mm_s=1000*observed, displacement_mm=1000*displacement,
                load_ratio=np.mean(normal)/(rig.mass.sum()*G),
                passed=bool(error < (.0001 if ratio < 1 else .1*theory)))


def probe_rig(c):
    if c.backend == "style3d":
        from .style_probe import StyleRig
        return StyleRig(c)
    return Rig(c)


def pad_rig(c, layers):
    """Opposing YAM pad boxes with unconstrained cloth between them."""
    rig = probe_rig(c)
    half = [.0072, .0017, .0082]  # YAM pad box dimensions
    gap = (layers-1)*c.radius+2*PAD_ONSET.get(c.backend, c.radius)
    if layers not in (1, 2, 4):
        raise ValueError("invalid stack")
    for sign in (-1, 1):
        rig.box([0, sign*(gap/2+half[1]), -.004], half, 1.)
    rest, faces = grid(c.mesh_mm, width=80)
    for i in range(layers):
        q = rest[:, [0, 2, 1]].copy()
        q[:, 1] += (i-(layers-1)/2)*c.radius
        q[:, 2] *= -1
        rig.panel(q, faces)
    rig.start()
    rig.m.gravity.numpy()[:] = 0

    def move(opening):
        for pos, sign in zip(rig.boxes, (-1, 1)):
            pos[1] = sign*(opening/2+half[1])
        return rig.tick()

    return rig, move, gap


def pinch(c, layers=1, compression_mm=.3, pull=False, target_N=None):
    """Symmetric prescribed gap or force control. Pull tests freeze the final gap."""
    rig, move, gap = pad_rig(c, layers)
    if not 0 < .001*compression_mm < gap:
        raise ValueError("invalid compression")
    closed = gap-.001*compression_mm
    for opening in np.linspace(gap, closed, c.hz//20):
        move(opening)
    if target_N is not None:
        if not 0 < target_N <= 5.:
            raise ValueError("invalid normal force protocol")
        # Preload in zero gravity, then use the same bounded integral servo
        # during suspension. It reads pad reactions only, never garment state.
        def regulate(opening):
            forces = rig.force()
            measured = (forces[1, 1]-forces[0, 1])/2
            if target_N > .2:
                speed = np.clip(.01*(measured-target_N), -.03, .03)
                return float(np.clip(opening+speed/c.hz, max(gap-.005, .0001), gap))
            speed = np.clip(.15*(measured-target_N), -.01, .01)
            return float(np.clip(opening+speed/c.hz, max(gap-.003, .0001), gap))
        for _ in range(c.hz//5):
            closed = regulate(closed)
            move(closed)
    weight = rig.mass.sum()*G
    rig.m.gravity.numpy()[:] = [0, 0, -G]
    n = c.hz//5
    wrenches, momentum, height = [], [], []
    for _ in range(n+c.hz//10):
        if target_N is not None:
            closed = regulate(closed)
        x = move(closed)
        height.append(x[:, 2].reshape(layers, -1).max(axis=1))
        momentum.append(rig.mass @ rig.state.particle_qd.numpy()[:, 2])
        wrenches.append(rig.force())
    forces = np.mean(wrenches[-n:], axis=0)
    expected = weight+(momentum[-1]-momentum[-n-1])*c.hz/n
    vertical = -forces[:, 2].sum()
    residual = abs(vertical-expected)/weight
    normal = float((forces[1, 1]-forces[0, 1])/2)
    slip = (height[-n-1]-height[-1])*1000
    held = bool(min(height[-1]) > -.010 and normal > 0 and max(abs(slip)) < 2.)
    row = dict(layers=layers, compression_mm=compression_mm, gap_mm=closed*1000,
               hold=held, slip_mm=slip.tolist(), normal_N=normal, weight_N=weight,
               reported_N=vertical, expected_N=expected, residual_fraction=residual,
               force_ok=bool(held and residual < .05))
    if target_N is not None:
        trace = np.array(wrenches[-n:])
        error = (trace[:, 1, 1]-trace[:, 0, 1])*.5/target_N-1.
        row.update(target_N=target_N, normal_rms_fraction=float(np.sqrt(np.mean(error**2))),
                   load_ok=bool(np.sqrt(np.mean(error**2)) < .1))
        row.pop("compression_mm")
    if pull:
        # Increase body force in known increments, record load when a layer first escapes.
        row["escape_N"] = None
        if held:
            for multiplier in (2, 4, 8, 16, 32, 64, 128):
                rig.m.gravity.numpy()[:] = [0, 0, -multiplier*G]
                for _ in range(c.hz//20):
                    z = rig.tick()[:, 2].reshape(layers, -1).max(axis=1)
                    if z.min() < -.015:
                        row["escape_N"] = multiplier*weight
                        break
                if row["escape_N"] is not None:
                    break
        row["passed"] = bool(held and row["escape_N"] is not None)
        if target_N is not None:
            row["passed"] = row["passed"] and row["force_ok"] and row["load_ok"]
    else:
        for opening in np.linspace(closed, .06, c.hz//20):
            move(opening)
        loads = []
        for _ in range(round(.15*c.hz)):
            x = rig.tick()
            loads.append(np.max(abs(rig.force())))
        row["released"] = bool(held and x[:, 2].max() < -.07 and max(loads[-c.hz//20:]) < .001)
        row["passed"] = row["force_ok"] and row["released"] and row.get("load_ok", True)
    return dict(**rig.timing(), **row)


def elastic(c, mode, scale=1.):
    """Measure deflection of a cantilever or axial extension under distributed load."""
    if mode not in ("bend", "stretch"):
        raise ValueError(mode)
    rig = Rig(c)
    q, f = grid(c.mesh_mm, width=80)
    # Clamp a 20 mm strip at the root. Exposed span is 100 mm at either resolution.
    fixed = q[:, 1] <= .020001
    tip = q[:, 1] > .11999
    if mode == "bend":
        rig.panel(q, f, bend=.00025*scale)
    else:
        rig.panel(q, f, stretch=80.*scale)
    for i in np.flatnonzero(fixed):
        rig.b.particle_flags[i] = 0
        rig.b.particle_mass[i] = 0.
    rig.start()
    rig.m.gravity.numpy()[:] = [0., 5*G, 0.] if mode == "stretch" else [0., 0., -G]
    samples = []
    for _ in range(round(.4*c.hz)):
        x = rig.tick()
        if np.max(abs(x[fixed]-q[fixed])) > 1.e-6:
            raise ValueError("fixture moved")
        samples.append(1000*(x[tip, 1].mean()-.12 if mode == "stretch" else -x[tip, 2].mean()))
    last = samples[-c.hz//10:]
    value = float(np.mean(last))
    return dict(**rig.timing(), scale=scale, mean_mm=value, range_mm=float(np.ptp(last)),
                passed=bool(0 < value < (105. if mode == "bend" else 15.)))


def hinge(c):
    """Small-angle bending against an independent damped rotational spring."""
    rig = Rig(c)
    length = .001*c.mesh_mm
    q = length*np.array([[-.5, 0, 0], [.5, 0, 0], [0, -1, 0], [0, 1, 0]], np.float32)
    rig.panel(q, np.array([[1, 0, 2], [0, 1, 3]], np.int32))
    for i in range(3):
        rig.b.particle_flags[i] = 0
        rig.b.particle_mass[i] = 0.
    rig.start()
    mass = c.density*length**2/6
    inertia = mass*length**2
    k, damping = .00025*length, .00001*length
    torque = .025*k
    rig.m.gravity.numpy()[:] = [0, 0, -torque/(mass*length)]
    angle = rate = 0.
    actual, predicted = [], []
    dt = 1/c.hz
    for i in range(round(.2*c.hz)):
        # Backward Euler at the same timestep, linearized about the flat pose.
        rate = (inertia*rate+dt*(torque-k*angle))/(inertia+dt*damping+dt**2*k)
        angle += rate*dt
        predicted.append(angle)
        p = rig.tick()[3]
        actual.append(np.arctan2(-p[2], p[1]))
    error = np.linalg.norm(np.subtract(actual, predicted))/np.linalg.norm(predicted)
    return dict(**rig.timing(), relative_error=float(error), final_rad=float(actual[-1]),
                expected_rad=angle, passed=bool(error < .05))
