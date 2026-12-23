"""Shared, CPU-only contact configuration for the YAM station and reference fixtures."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import newton
import warp as wp


PAD_ONSET = {"nedo-layers": .005, "nedo-pad": .005, "nedo-thin": .0015, "nedo-shell": .0015}
BACKENDS = ("vbd", "nedo", "nedo-quadratic", "nedo-anchored", "nedo-area", *PAD_ONSET)


def add_panel(builder, vertices, faces, *, density=.20, radius=.005, bend=.00025, stretch=80.):
    builder.add_cloth_mesh(pos=wp.vec3(), rot=wp.quat_identity(), scale=1., vel=wp.vec3(),
                           vertices=vertices, indices=faces.flatten().tolist(), density=density,
                           tri_ke=stretch, tri_ka=100., tri_kd=.0002, edge_ke=bend,
                           edge_kd=.00001, particle_radius=radius)


def build(builder, backend="vbd", iterations=8, *, epsilon=.01, detection_gap=.007,
          radius=.005, friction=.8):
    if backend not in BACKENDS or iterations < 1 or not 0 < epsilon <= 1:
        raise ValueError("invalid cloth backend, iteration count or friction epsilon")
    builder.color(include_bending=True)
    model = builder.finalize(device="cpu")
    model.soft_contact_ke, model.soft_contact_kd, model.soft_contact_mu = 1400., 0., friction
    pipeline = newton.CollisionPipeline(model, soft_contact_gap=.005, soft_contact_max=8192,
                                       enable_rigid_soft_full_surface_contact=True)
    options = dict(iterations=iterations, friction_epsilon=epsilon,
                   particle_enable_self_contact=True, particle_self_contact_margin=radius,
                   particle_self_contact_gap=detection_gap, particle_topological_contact_filter_threshold=0,
                   particle_vertex_contact_buffer_size=96, particle_edge_contact_buffer_size=128,
                   integrate_with_external_rigid_solver=True, collision_pipeline=pipeline)
    if backend.startswith("nedo"):
        import torch
        from newton_neural.nedo import SolverNeDO
        torch.set_num_threads(1)
        penalty = "quadratic" if backend == "nedo-quadratic" else "cubic"
        if backend in ("nedo-anchored", "nedo-area", *PAD_ONSET):
            from .anchored import AnchoredNeDO
            solver_type = AnchoredNeDO
            options["area_weighted"] = backend != "nedo-anchored"
            options["pad_onset"] = PAD_ONSET.get(backend)
            options["intercloth"] = backend == "nedo-layers"
            options["all_sides"] = backend == "nedo-shell"
        else:
            solver_type = SolverNeDO
        solver = solver_type(model, precision="fp32", compile=False, contact_penalty=penalty, **options)
    else:
        solver = newton.solvers.SolverVBD(model, particle_enable_tile_solve=False, **options)
    return model, solver
