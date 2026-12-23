"""CPU-only YAM linkage test. Hold arm poses fixed while VBD solves the jaws."""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import mujoco as mj
import newton
import numpy as np
import warp as wp

from .yam import BASES, PARK, PICK, downward, station


def pose(pos, quat):
    return wp.transform(wp.vec3(*pos), wp.quat(*quat[1:], quat[0]))


def inertia_tensor(m, i):
    rot = np.empty(9)
    mj.mju_quat2Mat(rot, m.body_iquat[i])
    r = rot.reshape(3, 3)
    return r @ np.diag(m.body_inertia[i]) @ r.T


def build(m, data, width):
    """Read compiled MJCF so nested frames and inherited collision classes survive."""
    b = newton.ModelBuilder(gravity=(0., 0., 0.))
    b.rigid_gap = .0005
    links = {0: -1}
    offsets = {0: wp.transform_identity()}
    pads = []
    for side in BASES:
        joints = []
        for i in range(m.body(side+"arm").id, m.body(side+"wrist_camera").id+1):
            name = m.body(i).name
            parent = links[m.body_parentid[i]]
            local = pose(m.body_pos[i], m.body_quat[i])
            if name.endswith("_pad"):
                # Weld the pad geometry onto its carriage.
                links[i], offsets[i] = parent, local
                continue
            finger = name.endswith("_finger")
            offsets[i] = wp.transform_identity()
            if not finger:
                # A fixture test. Kinematic links must be roots in Newton.
                xf = pose(data.xpos[i], data.xquat[i])
                links[i] = b.add_link(label=name, is_kinematic=True, xform=xf)
                root = b.add_joint_fixed(parent=-1, child=links[i], parent_xform=xf)
                if name.endswith("link_6"):
                    joints.append(root)
                else:
                    b.add_articulation([root])
                continue
            links[i] = b.add_link(label=name, mass=float(m.body_mass[i]),
                                  com=wp.vec3(*m.body_ipos[i]),
                                  inertia=wp.mat33(*inertia_tensor(m, i).flatten()),
                                  lock_inertia=True)
            j = m.body_jntadr[i]
            drive = {}
            if name.endswith("left_finger"):
                drive.update(target_ke=2000., target_kd=150., target_q=.0475)
            joints.append(b.add_joint_prismatic(
                parent=parent, child=links[i], parent_xform=local, label=name,
                axis=wp.vec3(*m.jnt_axis[j]), limit_lower=m.jnt_range[j, 0],
                limit_upper=m.jnt_range[j, 1], **drive))
            if name.endswith("right_finger"):
                b.add_articulation(joints)
                b.set_joint_mimic(joints[2], joints[1], coeffs=(0., 1.))

    for i in np.flatnonzero(m.geom_contype):
        body = m.geom_bodyid[i]
        xf = wp.transform_multiply(offsets[body], pose(m.geom_pos[i], m.geom_quat[i]))
        args = dict(body=links[body], xform=xf, cfg=b.ShapeConfig(ke=1.e5, mu=m.geom_friction[i, 0]))
        x, y, z = m.geom_size[i]
        if m.geom_type[i] == mj.mjtGeom.mjGEOM_BOX:
            b.add_shape_box(**args, hx=x, hy=y, hz=z)
        elif m.geom_type[i] == mj.mjtGeom.mjGEOM_CAPSULE:
            b.add_shape_capsule(**args, radius=x, half_height=y)
        else:
            raise ValueError(m.geom(i).name)
        if m.geom(i).name in ("Lleft_pad", "Lright_pad"):
            pads.append((links[body], xf.p))

    for s in BASES:
        for a, c in (("left_finger","right_finger"), ("arm", "link_1")):
            for x in b.body_shapes[links[m.body(s+a).id]]:
                for y in b.body_shapes[links[m.body(s+c).id]]:
                    b.add_shape_collision_filter_pair(x, y)
    if width:
        # Stationary gauge centred at the grasp site with its thickness along the slide.
        axis = data.xaxis[6]
        rotation = wp.quat_from_axis_angle(wp.vec3(0., 0., 1.), float(np.arctan2(axis[1], axis[0])))
        b.add_shape_box(body=-1, xform=wp.transform(wp.vec3(*PICK), rotation),
                        hx=width/2, hy=.015, hz=.006, cfg=b.ShapeConfig(ke=1.e5))
    b.joint_q[:] = data.qpos[[6, 7, 14, 15]].tolist()
    b.color()
    return b.finalize(device="cpu"), links, pads


def check(width):
    wp.init()
    wp.set_device("cpu")
    m = station()
    d = mj.MjData(m)
    d.qpos[:8] = downward(m, "L", PICK)
    d.qpos[8:] = downward(m, "R", PARK)
    mj.mj_forward(m, d)
    model, links, pads = build(m, d, width)
    state, out, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    for i, link in links.items():
        if i and not m.body(i).name.endswith("_pad"):
            np.testing.assert_allclose(state.body_q.numpy()[link, :3], d.xpos[i], atol=2e-6)
    wp.copy(model.body_q, state.body_q)
    wp.copy(out.body_q, state.body_q)
    solver = newton.solvers.SolverVBD(model, iterations=12,
                                      collision_pipeline=newton.CollisionPipeline(model))
    solver.reset(state)

    def positions():
        poses = state.body_q.numpy()
        return np.array([list(wp.transform_point(pose(poses[i, :3], poses[i, [6, 3, 4, 5]]), p))
                         for i, p in pads])

    initial = positions()
    np.testing.assert_allclose(initial, [d.geom(s).xpos for s in ("Lleft_pad", "Lright_pad")], atol=2e-6)
    for step in range(300):
        control.joint_target_q.numpy()[0] = max(0., .0475 - .00025*(step+1))
        state.clear_forces()
        solver.step(state, out, control, None, 1/300)
        state, out = out, state
    final = positions()
    travel = np.linalg.norm(final-initial, axis=1)
    return np.linalg.norm(final[0]-final[1]) - .0034, abs(travel[0]-travel[1])


if __name__ == "__main__":
    for gauge in (0., .03):
        gap, mismatch = check(gauge)
        print(f"gauge={1000*gauge:.1f} mm gap={1000*gap:.3f} mm travel mismatch={1000*mismatch:.3f} mm")
