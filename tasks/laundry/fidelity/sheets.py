"""Two independent cloth panels. No rigid bodies, pads or controller."""
import numpy as np

from .fixtures import probe_rig, grid, G, Setting


def panels(c, offset_mm=0):
    rig = probe_rig(c)
    # The lower cloth extends beyond the entire sliding path.
    bottom, f = grid(c.mesh_mm, width=160, length=120)
    bottom += [.020, -.060, 0.]
    top, t = grid(c.mesh_mm, width=60, length=60)
    top += [offset_mm*.001, -.030, c.radius]
    rig.panel(bottom, f)
    rig.panel(top, t)
    for i in range(len(bottom)):
        rig.b.particle_flags[i] = 0
        if c.backend != "style3d":
            rig.b.particle_mass[i] = 0.
    rig.start()
    return rig, len(bottom), top


def compression(c, offset_mm=0):
    """Sample the actual self-contact force kernel at prescribed parallel gaps."""
    rig, split, top = panels(c, offset_mm=offset_mm)
    rig.m.gravity.numpy()[:] = 0.
    rig.tick()  # build broad phase on both panels
    solver = rig.s
    values = []
    for mm in (0., .1, .3, .6, 1.):
        q = rig.state.particle_q
        q.numpy()[split:] = top-[0., 0., mm*.001]
        if c.backend == "style3d":
            f = rig.internal_force()
        else:
            solver.particle_q_prev.assign(q)
            solver.particle_forces.zero_()
            solver._evaluate_contact_forces(rig.state, rig.out, None, 1/c.hz)
            f = solver.particle_forces.numpy().astype(float)
        expected = .060**2*20000.*mm**2
        values.append(dict(closure_mm=mm, force_N=float(f[split:, 2].sum()),
                           expected_N=expected, imbalance_N=float(np.linalg.norm(f.sum(0)))))
    return dict(**rig.timing(), values=values, passed=all(
        abs(v["force_N"]-v["expected_N"]) < max(1.e-5, .05*v["expected_N"])
        and v["imbalance_N"] < .0001 for v in values))


def slide(c, ratio, offset_mm=0):
    rig, split, top = panels(c, offset_mm=offset_mm)
    bottom = rig.state.particle_q.numpy()[:split].copy()
    mass = rig.mass[split:]
    for _ in range(c.hz//20):
        rig.tick()
    before = rig.state.particle_q.numpy()[split:].copy()
    mu = rig.m.soft_contact_mu
    rig.m.gravity.numpy()[:] = [ratio*mu*G, 0., -G]
    for _ in range(c.hz//10):
        x = rig.tick()
        if not np.allclose(x[:split], bottom, atol=1.e-7, rtol=0):
            raise RuntimeError("lower sheet moved")
        if x[split:, 2].min() <= 0 or x[split:, 0].max() >= bottom[:, 0].max():
            raise RuntimeError("top sheet crossed or left lower sheet")
    dx = np.average(x[split:, 0]-before[:, 0], weights=mass)
    speed = np.average(rig.state.particle_qd.numpy()[split:, 0], weights=mass)
    theory = max(0., ratio-1)*mu*G*.1
    observed = abs(dx/.1) if ratio < 1 else speed
    return dict(**rig.timing(), observed_mm_s=float(observed*1000), expected_mm_s=theory*1000,
                passed=bool(abs(observed-theory) < max(.0001, .1*theory)))


def study(root, backend, workers, mode):
    from .suite import run
    if mode.startswith("sheets"):
        counts = (64, 128) if mode == "sheets-refined" else ((10,) if backend == "style3d" else (32,))
        configs = [Setting(backend, n, 2000, mm) for n in counts for mm in (20, 10)]
        probes = [("sheet-compression", dict(offset_mm=k)) for k in (0, 3)]
        probes.extend(("sheet-slide", dict(ratio=r)) for r in (.5, .9, 1.1, 1.5))
    else:
        counts = (10, 20) if backend == "style3d" else (64, 128)
        configs = [Setting(backend, n, 2000, mm) for n in counts for mm in (20, 10)]
        probes = [("pinch", dict(layers=int(mode[0]), target_N=1. if mode.endswith("-light") else 5.))]
    run(root/f"{backend}-{mode}", configs, workers, probes)


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("backend")
    p.add_argument("mode", choices=["sheets", "sheets-refined", "2", "4", "2-light", "4-light"])
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    study(args.root, args.backend, args.workers, args.mode)
