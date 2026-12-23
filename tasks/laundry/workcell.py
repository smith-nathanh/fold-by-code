"""CPU geometry check for the proposed laundry station. No physics or GPU.

Metres, radians, tabletop origin. Sources and assumptions in notes/laundry-workcell.md.
Each result concerns an isolated, vertically downward tool with free yaw. It says
nothing about paths, collisions, joint speeds, singularity margin or cloth contact.
"""
import argparse
from math import acos, atan2, cos, hypot, pi, sin, sqrt


# Nominal UR10e link lengths and offsets, using the standard DH convention.
D1, L2, L3, D4, D5, D6 = .1807, .6127, .57155, .17415, .11985, .11655
BASES = ((-.40, -.60, .25), (.40, -.60, .25))


def pad_geometry(angle):
    """Gap and axial distance to pad centres for Robotiq's parallel 2F-140 Xacro."""
    if not 0 <= angle <= .785:
        raise ValueError("outside finger joint limits")
    # The inner finger counter-rotates, so the pad's last offset is fixed.
    y, z = .031425 + .035430, .078899 - .004533
    half_gap = .030601 + y*cos(angle) - z*sin(angle) - .0271685
    length = .054663 + y*sin(angle) + z*cos(angle) + .047725
    return 2*half_gap, length


def pad_length(gap):
    """Invert the monotonic parallel linkage up to first pad contact."""
    if not 0 <= gap <= pad_geometry(0)[0]:
        raise ValueError("outside pad travel")
    low, high = 0., .785
    for _ in range(40):
        mid = (low+high)/2
        if pad_geometry(mid)[0] > gap:
            low = mid
        else:
            high = mid
    return pad_geometry(high)[1]


def vertical_ik(base, target, tool):
    """Yield UR10e joint angles for a pad midpoint, with wrist roll set to zero."""
    x, y, z = (t-b for t, b in zip(target, base, strict=True))
    # The lateral wrist offset projects onto the azimuthal axis of the base.
    if hypot(x, y) < D4:
        return
    radial = sqrt(max(0., x*x+y*y-D4*D4))
    for r in (radial, -radial):
        pan = atan2(y, x) + atan2(D4, r)
        for wrist in (pi/2, -pi/2):
            # With the tool vertical, shoulder + elbow + wrist 1 equals wrist 2.
            u, v = D5*sin(wrist)-r, D1-z-D6-tool
            c = (u*u+v*v-L2*L2-L3*L3) / (2*L2*L3)
            if abs(c) > 1:
                continue
            for elbow in (acos(c), -acos(c)):
                shoulder = atan2(v, u) - atan2(L3*sin(elbow), L2+L3*cos(elbow))
                bend = (wrist-shoulder-elbow+pi) % (2*pi) - pi
                yield pan, shoulder, elbow, bend, wrist, 0.


def targets():
    """Pad centre targets for layout screening, including difficult edge cases."""
    yield "basket centre", (-.95, -.10, -.16)
    for x in (-1.15, -.75):
        for y in (-.35, .15):
            yield "basket inset", (x, y, -.16)
    yield "centre handoff", (0., -.10, .45)
    for sign in (-1, 1):
        yield "raised spread", (sign*.65, -.20, 1.10)
        yield "folding surface", (sign*.45, .30, .04)
    yield "stack near edge", (.80, -.10, .50)
    yield "stack centre", (.95, -.10, .50)
    yield "inward support", (.70, -.10, .50)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gap-mm", type=float, default=12., help="distance between pad faces")
    parser.add_argument("--adapter-mm", type=float, default=0., help="additional axial mounting offset")
    args = parser.parse_args()
    if not 0 <= args.adapter_mm < float("inf"):
        parser.error("adapter must be finite and nonnegative")
    try:
        tool = pad_length(args.gap_mm/1000) + args.adapter_mm/1000
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Flange to pad midpoint {tool*1000:.1f} mm. Static IK only, no collisions checked.")
    print(f"{'Target':20}   x/m    y/m    z/m    left   right")
    for label, point in targets():
        reach = [next(vertical_ik(base, point, tool), None) is not None for base in BASES]
        print(f"{label:20}", *(f"{v:6.2f}" for v in point), *(f"{'yes' if ok else 'no':>6}" for ok in reach))


if __name__ == "__main__":
    main()
