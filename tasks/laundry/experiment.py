"""Compare Newton's cloth solvers under matched externally imposed finger motion."""
import argparse
from dataclasses import astuple
from importlib.metadata import version
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from .control import DECISION_S
from .scene import DEPTH, FINGER, GAP, Station, garments, jaws


CASES = ("ridge", "open", "flat", "drop")
HZ, ITERATIONS, DURATION = 300, 4, 3.90
# The extraction benchmark spends more solver iterations on the initial drop.
# The original solver-comparison experiment keeps its uniform four-iteration default.
SETTLE_ITERATIONS = 8
SETTLE_STEPS = round(DECISION_S * HZ)
VERTEX_CAPACITY, EDGE_CAPACITY = 96, 128


def _forces(contacts, obs, shape_body, offsets):
    """Sum the rigid-side forces by garment and jaw, excluding static scenery."""
    count = int(contacts.soft_contact_count.numpy()[0])
    if count >= contacts.soft_contact_max:
        raise RuntimeError("soft contact buffer saturated")
    start = contacts.rigid_contact_max
    forces = obs.contact_f.numpy()[start:start+count, :3]
    bodies = shape_body[contacts.soft_contact_shape.numpy()[:count]]
    moving = bodies >= 0
    vertex = contacts.soft_contact_indices.numpy()[:count, 0]
    garment = np.searchsorted(offsets[1:], vertex[moving], side="right")
    result = np.zeros((len(offsets)-1, 2, 3))
    np.add.at(result, (garment, bodies[moving]), forces[moving])
    return result


def trial(name, seed=0, case="ridge", gap=GAP, depth=DEPTH, *, controller=None,
          settle_iterations=ITERATIONS):
    """Step a single CPU world continuously, from initial drop to retraction."""
    if case not in CASES:
        raise ValueError("unknown fixture")
    motion = dict(gap=.12 if case == "open" else gap, depth=depth, drop=case == "drop")
    station = Station()
    times = np.arange(round(DURATION*HZ)+1) / HZ
    fingers = np.stack([jaws(t, station, **motion) for t in times])
    meshes = garments(seed, ridge=case != "flat", drop=case == "drop")
    capture = simulate(name, station, meshes, fingers, controller=controller,
                       settle_iterations=settle_iterations)
    if controller is None:
        capture.update(gap=motion["gap"], depth=depth)
    return dict(capture, solver=name, seed=seed, case=case)


def simulate(name, station, meshes, fingers, *, controller=None, settle_iterations=ITERATIONS):
    """Run one uninterrupted CPU trajectory. Pass any number of garments.

    Fingers is a (steps+1, 2, 3) array of world-space jaw centers at HZ.
    Further actions can extend this array without resetting either garment.
    Only the basket trial and its scorer prescribe two items and 3.9 seconds.
    """
    if not isinstance(settle_iterations, int) or settle_iterations < 1:
        raise ValueError("settle_iterations must be a positive integer")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import warp as wp
    wp.init()
    wp.set_device("cpu")
    import newton

    if name not in ("vbd", "nedo"):
        raise ValueError("unsupported solver")
    b = newton.ModelBuilder()

    def pose(p):
        return wp.transform(wp.vec3(*p), wp.quat_identity())

    for box in station.boxes():
        b.add_shape_box(-1, xform=pose(box[:3]), hx=box[3], hy=box[4], hz=box[5],
                        cfg=b.ShapeConfig(mu=.45, ke=1400., kd=0.))
    for p in fingers[0]:
        index = b.add_body(xform=pose(p), is_kinematic=True)
        b.add_shape_box(index, hx=FINGER[0], hy=FINGER[1], hz=FINGER[2],
                        cfg=b.ShapeConfig(mu=1.5, ke=1400., kd=0.))
    points, reference, triangles, offsets = [], [], [], [0]
    for rest, faces, xyz in meshes:
        b.add_cloth_mesh(pos=wp.vec3(), rot=wp.quat_identity(), scale=1., vel=wp.vec3(),
                         vertices=rest, indices=faces.flatten().tolist(), density=.20,
                         tri_ke=80., tri_ka=100., tri_kd=.0002, edge_ke=.00025,
                         edge_kd=.00001, particle_radius=.009)
        reference.append(rest)
        points.append(xyz)
        triangles.append(faces+offsets[-1])
        offsets.append(offsets[-1]+len(rest))
    b.color(include_bending=True)
    model = b.finalize(device='cpu')
    model.soft_contact_ke, model.soft_contact_kd, model.soft_contact_mu = 1400., 0., .8
    pipeline = newton.CollisionPipeline(model, soft_contact_gap=.009,
                                        enable_rigid_soft_full_surface_contact=True)
    opts = dict(iterations=ITERATIONS, particle_enable_self_contact=True,
                particle_self_contact_margin=.005, particle_self_contact_gap=.007,
                particle_topological_contact_filter_threshold=0,
                particle_vertex_contact_buffer_size=VERTEX_CAPACITY,
                particle_edge_contact_buffer_size=EDGE_CAPACITY,
                integrate_with_external_rigid_solver=True, collision_pipeline=pipeline)
    if name == 'nedo':
        import torch
        from newton_neural.nedo import SolverNeDO
        torch.set_num_threads(1)
        solver = SolverNeDO(model, precision='fp32', compile=False, **opts)
    else:
        solver = newton.solvers.SolverVBD(model, particle_enable_tile_solve=False, **opts)
    state, out = model.state(), model.state()
    control = model.control()
    solver.reset(state)
    state.particle_q.assign(np.vstack(points))
    solver.rebuild_bvh(state)
    obs = solver.observables([solver.ObservableKind.CONTACT_F])
    info = solver.trimesh_collision_info
    bodies = model.shape_body.numpy()
    times = np.arange(len(fingers)) / HZ
    decision = -1
    extra = {}
    if controller is not None:
        from .camera import observe
        from .control import Observation, motion, regulate
        decision = SETTLE_STEPS
        fingers = fingers.copy()
    poses = state.body_q.numpy().copy()
    xyz = np.empty((len(times), offsets[-1], 3), np.float32)
    xyz[0] = state.particle_q.numpy()
    forces = np.zeros((len(times), len(points), 2, 3))
    peak = np.zeros(2, dtype=int)
    pick = None
    for step in range(1, len(times)):
        if pick is not None and pick.force and .86 <= times[step] <= 3.12:
            fingers[step] = regulate(pick, times[step], fingers[step], fingers[step-1],
                                     forces[step-1].sum(axis=0), HZ)
        # With external integration Newton expects the *next* rigid poses in
        # the output state. The solver computes slip from the two sets of poses.
        state.clear_forces()
        poses[:, :3] = fingers[step]
        out.body_q.assign(poses)
        # The fixed and guided trajectories share all steps through the
        # observation. Change the solve budget in-place without resetting
        # positions, velocities, contact history, the time step or materials.
        solver.iterations = settle_iterations if step <= SETTLE_STEPS else ITERATIONS
        solver.step(state, out, control, None, 1/HZ, observables=obs)
        state, out = out, state
        xyz[step] = state.particle_q.numpy()
        forces[step] = _forces(solver.contacts, obs, bodies, offsets)
        peak = np.maximum(peak, [info.vertex_colliding_triangles_count.numpy().max(),
                                 info.edge_colliding_edges_count.numpy().max()])
        if not np.isfinite(xyz[step]).all() or not np.isfinite(forces[step]).all():
            raise FloatingPointError(f"non-finite state at step {step}")
        if np.abs(xyz[step]).max() > 2:
            raise FloatingPointError(f"garment left the scene at step {step}")
        if step == decision:
            rgb, depth = observe(xyz[step], np.vstack(triangles), offsets, station.boxes(), fingers[step], FINGER)
            view = Observation(rgb, depth, fingers[step].copy(), forces[step].sum(axis=0))
            pick = controller(view)
            fingers[step+1:] = motion(pick, station, fingers[step], times[step+1:])
            extra = dict(decision_step=step, pick=np.array(astuple(pick)))
    return dict(**extra, xyz=xyz, rest=np.vstack(reference), jaws=fingers, time=times,
                boxes=station.boxes(), offsets=np.array(offsets), finger_half=FINGER,
                triangles=np.vstack(triangles), jaw_forces=forces, peak_contacts=peak,
                contact_capacity=np.array([VERTEX_CAPACITY, EDGE_CAPACITY]),
                hz=HZ, iterations=ITERATIONS, settle_iterations=settle_iterations,
                settle_steps=min(SETTLE_STEPS, len(times)-1))


def run(out, name, case, seed, gap, depth):
    from .score import score

    packages = ["newton", "warp-lang", "numpy"]
    if name == "nedo":
        packages += ["newton-neural", "torch"]
    label = f"{name}-{case}-{seed}"
    record = dict(solver=name, case=case, seed=seed, device="cpu", hz=HZ, iterations=ITERATIONS,
                  gap=.12 if case == "open" else gap, depth=depth,
                  versions={p: version(p) for p in packages})
    print(f"Running {label} on CPU", flush=True)
    start = perf_counter()
    try:
        data = trial(name, seed, case, gap, depth)
        record["simulation_s"] = round(perf_counter() - start, 2)
        np.savez_compressed(out / (label + ".npz"), **data)
        record.update(score(data))
    except (FloatingPointError, RuntimeError) as error:
        record.update(error=str(error), controlled_transfer=False, clean_transfer=False)
    (out / (label + ".json")).write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(label, json.dumps(record), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", choices=["nedo", "vbd", "both"], default="both")
    parser.add_argument("--case", choices=CASES, default="ridge")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--gap", type=float, default=GAP, help="closed aperture in metres")
    parser.add_argument("--depth", type=float, default=DEPTH, help="lowest fingertip height above floor in metres")
    parser.add_argument("--out", type=Path, default=Path("results/basket"))
    args = parser.parse_args()
    if not (0 < args.gap <= .12 and 0 <= args.depth < Station.rim) or min(args.seeds) < 0:
        parser.error("invalid aperture, fingertip height, or negative seed")
    names = ["nedo", "vbd"] if args.solver == "both" else [args.solver]
    args.out.mkdir(parents=True, exist_ok=True)
    failures = []
    for seed in args.seeds:
        for name in names:
            report = run(args.out, name, args.case, seed, args.gap, args.depth)
            if "error" in report:
                failures.append(report["error"])
    if failures:
        raise SystemExit(failures)


if __name__ == "__main__":
    main()
