"""Look at the fabric without a robot: a clamped strip, then a held and dropped shirt.

python -m tasks.laundry.apparel_check strip OUT.json
python -m tasks.laundry.apparel_check drop OUT.npz

Velocity damping settles the strip and the hold. The fall after release is undamped.
"""
import argparse
import json
import time

import numpy as np

from .apparel import Fabric, _delaunay, add, edge_stiffness, tee


def elastica(length, fabric, n=400):
    """Reach and drop of a heavy inextensible strip clamped level at its root.

    Newton's method on the slope at n points. Bending resists the root angle,
    and each point carries the weight of the strip beyond it.
    """
    ds = length/n
    load = fabric.density*9.81/fabric.bending*(length-ds*np.arange(1, n+1))
    load[-1] = 0.
    lap = (2*np.eye(n)-np.eye(n, k=1)-np.eye(n, k=-1))/ds**2
    lap[-1, -1] = 1/ds**2
    angle = np.zeros(n)
    for _ in range(100):
        step = np.linalg.solve(lap+np.diag(load*np.sin(angle)), load*np.cos(angle)-lap@angle)
        angle += step*min(1., .3/abs(step).max())
        if abs(step).max() < 1e-10:
            break
    else:
        raise RuntimeError("elastica did not converge")
    mid = (angle+np.r_[0, angle[:-1]])/2
    return np.cos(mid).sum()*ds, np.sin(mid).sum()*ds


def _solver(builder, fabric, iterations):
    from .fidelity.backend import build
    return build(builder, "nedo", iterations, radius=fabric.spacing, detection_gap=1.4*fabric.spacing)


def _advance(model, solver, states, steps, hz, keep, record=0, frames=None):
    s, out = states
    control = model.control()
    for i in range(steps):
        s.clear_forces()
        solver.step(s, out, control, None, 1/hz)
        s, out = out, s
        if keep < 1:
            s.particle_qd.assign(s.particle_qd.numpy()*keep)
        if record and (i+1) % record == 0:
            x = s.particle_q.numpy().copy()
            if not np.isfinite(x).all() or abs(x).max() > 3:
                raise FloatingPointError(f"unstable at step {i}")
            frames.append(x)
    return s, out


def strip(h, overhang=.02, width=.06, clamp=.04, iterations=128, hz=500, seconds=1., fabric=Fabric()):
    """Compare a drooping strip with the exact heavy-strip curve.

    The first free triangle hinges about the last clamped row, so its slope
    belongs to its midpoint and the effective root sits h/2 behind the clamp.
    Use h of 5 mm or less: the default fabric bends over about 10 mm.
    """
    import newton
    import warp as wp
    rng = np.random.default_rng(0)
    nx, ny = round((overhang+clamp)/h), max(2, round(width/h))
    gx, gy = np.meshgrid(np.linspace(-clamp, overhang, nx+1), np.linspace(0, width, ny+1), indexing="ij")
    p = np.c_[gx.ravel(), gy.ravel()]
    inner = (p[:, 0] > 1e-6) & (p[:, 0] < overhang-1e-6) & (p[:, 1] > 1e-6) & (p[:, 1] < width-1e-6)
    p[inner] += rng.uniform(-.2*h, .2*h, (inner.sum(), 2))
    faces = _delaunay(p+rng.uniform(-1e-7*h, 1e-7*h, p.shape))
    a, b = p[faces[:, 1]]-p[faces[:, 0]], p[faces[:, 2]]-p[faces[:, 0]]
    faces = faces[abs(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]) > 1e-3*h*h]
    rest = np.c_[p, np.zeros(len(p))]
    builder = newton.ModelBuilder()
    builder.add_cloth_mesh(pos=wp.vec3(), rot=wp.quat_identity(), scale=1., vel=wp.vec3(),
                           vertices=rest, indices=faces.ravel().tolist(), density=fabric.density,
                           tri_ke=fabric.shear, tri_ka=fabric.area, tri_kd=.0002,
                           edge_ke=edge_stiffness(rest, faces, fabric.bending), edge_kd=.00001,
                           particle_radius=fabric.spacing)
    for i in np.flatnonzero(p[:, 0] < 1e-6):
        builder.particle_mass[i] = 0.
    model, solver = _solver(builder, fabric, iterations)
    s, out = model.state(), model.state()
    solver.reset(s)
    solver.rebuild_bvh(s)
    s, out = _advance(model, solver, (s, out), int(seconds*hz), hz, .97)
    tip = s.particle_q.numpy()[p[:, 0] > overhang-1e-6]
    x, z = elastica(overhang+h/2, fabric)
    return dict(h_mm=h*1000, overhang_mm=overhang*1000, iterations=iterations, hz=hz,
                tip_drop_mm=float(-tip[:, 2].mean()*1000), exact_drop_mm=z*1000,
                tip_reach_mm=float(tip[:, 0].mean()*1000), exact_reach_mm=(x-h/2)*1000,
                error=float(-tip[:, 2].mean()/z-1),
                speed_mm_s=float(np.linalg.norm(s.particle_qd.numpy(), axis=1).max()*1000))


def drop(h, iterations=32, hz=500, hold=1.2, fall=.8, fabric=Fabric()):
    """Pinch front and back at the chest, let the shirt hang, then let go."""
    import newton
    garment = tee(h)
    builder = newton.ModelBuilder()
    add(builder, garment, fabric)
    builder.add_ground_plane()
    pinch = np.argsort(np.linalg.norm(garment.rest[:, :2]-[.08, .50], axis=1))
    side = garment.points[pinch, 2] > 0
    held = np.r_[pinch[side][:3], pinch[~side][:3]]
    masses = [builder.particle_mass[i] for i in held]
    for i in held:
        builder.particle_mass[i] = 0.
    model, solver = _solver(builder, fabric, iterations)
    s, out = model.state(), model.state()
    solver.reset(s)
    s.particle_q.assign(garment.points+np.array([0, 0, .75], np.float32))
    solver.rebuild_bvh(s)
    frames, start = [], time.time()
    s, out = _advance(model, solver, (s, out), int(hold*hz), hz, .995, hz//25, frames)
    released = len(frames)
    mass, inverse = model.particle_mass.numpy(), model.particle_inv_mass.numpy()
    mass[held], inverse[held] = masses, 1/np.array(masses)
    model.particle_mass.assign(mass)
    model.particle_inv_mass.assign(inverse)
    solver.notify_model_changed(newton.ModelFlags.ALL)  # the optimizer caches which points are held
    s, out = _advance(model, solver, (s, out), int(fall*hz), hz, 1., hz//25, frames)
    if frames[-1][held, 2].max() > frames[released-1][held, 2].max()-.05:
        raise RuntimeError("the shirt did not fall after release")
    return dict(xyz=np.array(frames), faces=garment.faces, rest=garment.rest, released=released,
                h=h, iterations=iterations, hz=hz, wall_seconds=time.time()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("strip", "drop"))
    parser.add_argument("output")
    parser.add_argument("--h", type=float, help="mesh spacing in metres")
    parser.add_argument("--overhang", type=float, default=.02)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--hz", type=int, default=500)
    args = parser.parse_args()
    is_strip = args.case == "strip"
    args.h = args.h or (.005 if is_strip else .02)
    args.iterations = args.iterations or (128 if is_strip else 32)
    if is_strip:
        result = strip(args.h, args.overhang, iterations=args.iterations, hz=args.hz)
        with open(args.output, "w") as f:
            json.dump(result, f, indent=1)
        print(json.dumps(result))
    else:
        np.savez_compressed(args.output, **drop(args.h, args.iterations, args.hz))
