"""Offline checks of recorded dual-YAM motions and cloth against arm capsules."""
import mujoco as mj
import numpy as np


def _distance(triangles, half):
    """Distance from each triangle to a local Z axis segment with endpoints ±half."""
    a, b, c = np.moveaxis(triangles, 1, 0)
    normal = np.cross(b-a, c-a)
    norm2 = np.sum(normal**2, axis=1)
    best = np.full(len(a), np.inf)
    # The closest point in the triangle interior is either a crossing
    # or an orthogonal projection of a segment endpoint.
    dot = np.sum(normal*a, axis=1)
    intersection = np.divide(dot, normal[:, 2], out=np.full(len(a), np.inf),
                             where=normal[:, 2] != 0)
    for z in (-half, half, intersection):
        point = np.zeros_like(a)
        point[:, 2] = np.clip(z, -half, half)
        height = np.sum((point-a)*normal, axis=1)
        inside = norm2 > 0
        for p, q in ((a, b), (b, c), (c, a)):
            inside &= np.sum(normal*np.cross(q-p, point-p), axis=1) >= 0
        distance = height[inside]**2 / norm2[inside]
        best[inside] = np.minimum(best[inside], distance)
    # On each edge the distance function is piecewise quadratic. Its
    # minimizer is an XY projection or a projection of an endpoint.
    for p, q in ((a, b), (b, c), (c, a)):
        u = q-p
        for z in (None, -half, half):
            v = p.copy()
            w = u.copy()
            if z is None:
                v[:, 2] = w[:, 2] = 0.
            else:
                v[:, 2] -= z
            w2 = np.sum(w*w, axis=1)
            t = np.divide(-np.sum(v*w, axis=1), w2, out=np.zeros_like(w2), where=w2 > 0)
            point = p + u*np.clip(t[:, None], 0., 1.)
            point[:, 2] -= np.clip(point[:, 2], -half, half)
            best = np.minimum(best, np.sum(point**2, axis=1))
    return np.sqrt(best)


def rigid_clearance(model, qpos):
    """Replay loaded configurations and name each rigid contact pair."""
    d = mj.MjData(model)
    cameras = [model.geom(name).id for name in ("Ld405", "Rd405")]
    hits = {}
    closest = np.inf
    for step, q in enumerate(qpos, 1):
        d.qpos[:] = q
        mj.mj_fwdPosition(model, d)
        gap = mj.mj_geomDistance(model, d, *cameras, 2., None)
        closest = min(closest, gap)
        for c in d.contact:
            key = tuple(model.geom(i).name or model.body(model.geom_bodyid[i]).name
                        for i in c.geom)
            row = hits.setdefault(key, dict(pair=list(key), first_step=step,
                                             last_step=0, frames=0, depth_mm=0.))
            if row["last_step"] != step:
                row["frames"] += 1
                row["last_step"] = step
            row["depth_mm"] = max(row["depth_mm"], -1000*float(c.dist))
    return dict(min_camera_gap_mm=float(closest*1000), rigid_pairs=list(hits.values()))


def capsule_intrusion(model, qpos, xyz, faces):
    d = mj.MjData(model)
    ids = np.flatnonzero((model.geom_type == mj.mjtGeom.mjGEOM_CAPSULE)
                         & (model.geom_contype != 0))
    radii, half = model.geom_size[ids, :2].T
    worst = 0.
    for q, p in zip(qpos, xyz, strict=True):
        d.qpos[:] = q
        mj.mj_fwdPosition(model, d)
        origins = d.geom_xpos[ids]
        rotations = d.geom_xmat[ids].reshape(-1, 3, 3)
        extents = abs(rotations[:, :, 2])*half[:, None]+radii[:, None]
        candidates = ((origins+extents >= p.min(axis=0))
                      & (origins-extents <= p.max(axis=0))).all(axis=1)
        if not candidates.any():
            continue
        tri = p[faces]
        lo, hi = tri.min(axis=1), tri.max(axis=1)
        for k in np.flatnonzero(candidates):
            origin, extent = origins[k], extents[k]
            active = ((lo <= origin+extent) & (hi >= origin-extent)).all(axis=1)
            if active.any():
                local = (tri[active]-origin) @ rotations[k]
                worst = max(worst, float(radii[k]-_distance(local, half[k]).min()))
    return worst


def motion_stats(model, data):
    """Measured speeds and tracking, without assuming controller safety settings."""
    v, q = data["qvel"], data["qpos"]
    sites = np.stack([data["site"], data["right_site"]], axis=1)
    target = data["command"][:, :, :3]
    dt = model.opt.timestep
    limits = model.jnt_range
    force = model.actuator_forcerange
    effort = data["actuator_force"]
    if not all(np.isfinite(a).all() for a in (v, q, sites, target, effort)):
        raise ValueError("nonfinite arm history")
    result = {}
    for k, label in enumerate(("left", "right")):
        arm = slice(8*k, 8*k+6)
        gap = slice(8*k+6, 8*k+8)
        motor = slice(7*k, 7*k+7)
        margin = np.minimum(q[:, arm]-limits[arm, 0], limits[arm, 1]-q[:, arm])
        peak_effort = np.max(abs(effort[:, motor])/force[motor, 1], axis=0)
        result[label] = dict(peak_joint_rad_s=np.max(abs(v[:, arm]), axis=0).tolist(),
                             peak_opening_m_s=float(abs(v[:, gap].sum(axis=1)).max()),
                             peak_site_m_s=float(np.linalg.norm(np.diff(sites[:, k], axis=0), axis=1).max()/dt),
                             tracking_mm=float(1000*np.linalg.norm(sites[:, k]-target[:, k], axis=1).max()),
                             min_joint_margin_rad=float(margin.min()),
                             peak_effort_fraction=peak_effort.tolist())
    return result
