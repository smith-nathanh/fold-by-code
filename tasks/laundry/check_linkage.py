"""CPU smoke test for an unloaded 1:1 gripper linkage, independent of the cloth.

Run with results/laundry-cpu/bin/python -m tasks.laundry.check_linkage
Only the first joint is driven. The mirrored second joint must follow via the
solver's mimic constraint. This tests a pair of links, not a vendor gripper.
"""
import argparse
import os

import numpy as np


def check(solver_name, kind):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import warp as wp
    wp.init()
    wp.set_device("cpu")
    import newton

    builder = newton.ModelBuilder(gravity=(0., 0., 0.))
    base = builder.add_link(is_kinematic=True)
    root = builder.add_joint_fixed(parent=-1, child=base)
    revolute = kind == "revolute"
    if revolute:
        target, stiffness, damping = .35, .08, .004
        joint = builder.add_joint_revolute
    else:
        target, stiffness, damping = .020, 200., 8.
        joint = builder.add_joint_prismatic

    links, joints = [], []
    for side in (-1, 1):
        mount = wp.transform(wp.vec3(side * .08, 0., 0.), wp.quat_identity())
        link = builder.add_link(xform=mount)
        builder.add_shape_box(link, hx=.01, hy=.015, hz=.04, cfg=builder.ShapeConfig(density=1000.))
        axis = wp.vec3(0., -side, 0.) if revolute else wp.vec3(-side, 0., 0.)
        drive = dict(target_q=target, target_ke=stiffness, target_kd=damping) if side == -1 else {}
        joints.append(joint(parent=base, child=link, axis=axis, parent_xform=mount, **drive))
        links.append(link)
    builder.add_articulation([root, *joints])
    builder.set_joint_mimic(joints[1], joints[0], coeffs=(0., 1.))
    builder.color()
    model = builder.finalize(device="cpu")
    options = dict(iterations=8, collision_pipeline=newton.CollisionPipeline(model))
    if solver_name == "nedo":
        import torch
        from newton_neural.nedo import SolverNeDO
        torch.set_num_threads(1)
        solver = SolverNeDO(model, precision="fp32", compile=False, **options)
    else:
        solver = newton.solvers.SolverVBD(model, **options)

    state, out, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    solver.reset(state)
    initial = state.body_q.numpy()[links, 0].copy()
    for _ in range(150):
        state.clear_forces()
        solver.step(state, out, control, None, 1 / 300)
        state, out = out, state

    # Measure actual poses, never reconstruct the follower from its leader.
    poses = state.body_q.numpy()[links]
    if not np.isfinite(poses).all():
        raise FloatingPointError("non-finite link pose")
    if revolute:
        # Warp stores the quaternion as x, y, z, w. Measure rotation about Y.
        displacement = 2 * np.arctan2(poses[:, 4], poses[:, 6])
    else:
        displacement = poses[:, 0] - initial
    leader, follower = displacement * np.array([1., -1.])
    return target, leader, follower


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", choices=("vbd", "nedo", "both"), default="both")
    args = parser.parse_args()
    names = ("vbd", "nedo") if args.solver == "both" else (args.solver,)
    for kind, unit in (("revolute", "rad"), ("prismatic", "m")):
        for name in names:
            target, leader, follower = check(name, kind)
            print(f"{name} {kind} ({unit}) target={target:.6f} leader={leader:.6f} "
                  f"follower={follower:.6f} mismatch={abs(leader-follower):.6f}", flush=True)


if __name__ == "__main__":
    main()
