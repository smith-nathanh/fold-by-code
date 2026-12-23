"""Dual YAM station. MuJoCo compiles the source frames and checks sampled poses."""
from math import acos, atan2, cos, hypot, pi, sin, sqrt
from pathlib import Path

import mujoco as mj
import numpy as np

ASSET = Path("results/yam-4310/yam_linear_4310.xml")
BASES = {"L": -.35, "R": .35}
PICK = (-.62, -.15, .04)
HANDOFF = (0., -.10, .16)
PARK = (.35, .01, .24)


def station(rim=.12, *, payload=None):
    spec = mj.MjSpec()
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST

    def box(name, pos, half, color):
        spec.worldbody.add_geom(name=name, type=mj.mjtGeom.mjGEOM_BOX,
                                pos=pos, size=half, rgba=(*color, 1))

    box("table", (0, 0, -.02), (.8, .35, .02), (.75, .66, .54))
    basket = (.27, .53, .61)
    box("floor", (-.62, -.15, .005), (.18, .20, .005), basket)
    for sign in (-1, 1):
        box(f"side{sign}", (-.62 + sign*.175, -.15, rim/2), (.005, .20, rim/2), basket)
        box(f"end{sign}", (-.62, -.15 + sign*.195, rim/2), (.17, .005, rim/2), basket)
    for side, x in BASES.items():
        box(side+"mount", (x, -.30, .09), (.05, .05, .09), (.25, .25, .25))
        frame = spec.worldbody.add_frame(pos=[x, -.30, .18], quat=[sqrt(.5), 0, 0, sqrt(.5)])
        spec.attach(mj.MjSpec.from_file(str(ASSET)), prefix=side, frame=frame)
    if payload is not None:
        payload(spec)
    return spec.compile()


def downward(model, side, point, gap=.095, yaw=0.):
    """Elbow-up branch for the pinned 134.7 mm grasp site, world metres."""
    x, y, z = point
    u, v = y + .30, BASES[side] - x
    a, b = .264, hypot(.245, .060)
    r, h = hypot(u, v) - .020, z - .18 + .14
    c = (r*r + h*h - a*a - b*b) / (2*a*b)
    if abs(c) > 1 or not 0 <= gap <= .095:
        raise ValueError(f"outside downward workspace or opening: {point}, {gap}")
    delta = -acos(c)
    q3 = delta + pi - atan2(.060, .245)
    q2 = (pi - atan2(h, r) + atan2(b*sin(delta), a+b*cos(delta))) % (2*pi)
    q = np.array([atan2(v, u), q2, q3, q2-q3-pi/2, 0., yaw, gap/2, gap/2])
    lo, hi = model.jnt_range[:8].T
    if not np.all((lo <= q) & (q <= hi)):
        raise ValueError(f"joint limit at {point}: {q}")
    return q


def route(lift=.22):
    return [(-.62, -.15, lift), PICK, (-.62, -.15, lift),
            (-.44, -.10, lift), (-.32, -.10, lift), HANDOFF]


def sweep(model, points, samples=100):
    data = mj.MjData(model)
    data.qpos[8:] = downward(model, "R", PARK)
    worst = 0.
    hits = set()
    count = 0
    for start, end in zip(points, points[1:]):
        for p in np.linspace(start, end, samples+1):
            data.qpos[:8] = downward(model, "L", p)
            mj.mj_forward(model, data)
            worst = max(worst, np.linalg.norm(data.site("Lgrasp_site").xpos-p))
            for contact in data.contact:
                hits.add(tuple(model.geom(i).name or model.body(model.geom_bodyid[i]).name
                               for i in contact.geom))
            count += 1
    return count, worst, hits


if __name__ == "__main__":
    m = station()
    for height in (.12, .20, .22):
        model = m if height == .12 else station(height)
        for lift in (.22, .27):
            count, error, hits = sweep(model, route(lift))
            print(f"rim={height} lift={lift} samples={count} max_error={error:.2g} m contact_pairs={len(hits)}")
