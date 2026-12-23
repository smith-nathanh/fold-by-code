"""Isolated stack feasibility trial with two previously folded shapes at rest."""
import argparse
import numpy as np

from .yam_cloth import Episode
from .yam import station
from .yam_score import geometry_ok, strain, intrusion, diagnostics
from .yam_footprint import material_metrics, stack_profile


def stack(view, *, x=.022, z=.025, lift=.19):
    """Grasp across a crease, carry it clear of the lower layer and release."""
    def move(dt, a, b, h, gap):
        right = [a, b, h, gap, min(2.045, np.arctan2(.35-a, .30+b)+1.17)]
        return dt, np.array([[-.32, .03, .23, .095, 0.], right])
    return [move(1.65, x, -.099, .14, .072),
            move(.85, x, -.099, z, .072), move(.75, x, -.099, z, .006),
            move(.95, x, -.099, lift, .004), move(3.1, .646, -.173, lift, .004),
            move(.9, .646, -.173, .092, .004), move(.65, .646, -.173, .092, .083),
            move(.75, .646, -.173, .21, .083)]


def fixture(lower, upper, **options):
    layers = []
    for source in (lower, upper):
        with np.load(source) as data:
            if len(data["offsets"]) != 2:
                raise ValueError("use single-pattern recordings for initial shapes")
            layers.append((data["rest"], data["faces"], data["xyz"][-1]))
    park = [[-.32, .03, .23, .095, 0.], [.35, .01, .24, .095, 0.]]
    live = Episode(park, layers, iterations=8)
    for dt, target in stack(live.observe(), **options):
        live.move(dt, target)
    return dict(live.recording(), pattern="Shorts on towel", isolated_stack=True)


def evaluate(data):
    items = []
    result = {}
    for name, lo, hi in zip(("towel", "shorts"), data["offsets"][:-1], data["offsets"][1:]):
        faces = data["faces"]
        faces = faces[(faces[:, 0] >= lo) & (faces[:, 0] < hi)]-lo
        tail = data["xyz"][-100:, lo:hi]
        rest = data["rest"][lo:hi]
        result[name] = dict(material_metrics(tail[-1], rest, faces),
                            center_m=tail[-1].mean(axis=0).tolist(),
                            inside=bool((abs(tail[:, :, :2]-[.62, -.15]) <= [.18, .20]).all()),
                            motion_mm=float(1000*np.linalg.norm(tail-tail[0], axis=2).max()))
        items.append((name, tail[-1], faces))
    result["support"] = stack_profile(items) if all(result[k]["inside"] for k in result) else []
    result["released"] = bool(abs(data["wrench"][-100:]).max() < .001)
    return result


def audit(data):
    result = evaluate(data)
    xyz, rest, faces = data["xyz"], data["rest"], data["faces"]
    if (not data["isolated_stack"] or len(data["offsets"]) != 3 or len(xyz) != 4800
            or not np.allclose(data["time"], np.arange(1, len(xyz)+1)*.002)):
        raise ValueError("expected complete placement fixture")
    result.update(geometry_stride=1, arm_contact_steps=int(np.count_nonzero(data["rigid_contacts"])),
                  buffers_clear=bool((data["peak"] < [96, 128]).all()))
    result.update(strain(xyz, rest, faces))
    result.update(diagnostics(xyz, faces, data["offsets"]))
    result["box_intrusion_mm"] = 1000*intrusion(station(), data["qpos"], xyz, faces)
    result["geometry_ok"] = geometry_ok(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("--lower", default="results/yam-tow19.npz")
    parser.add_argument("--upper", default="results/yam-single-shorts.npz")
    parser.add_argument("--x", type=float, default=.022)
    parser.add_argument("--z", type=float, default=.025)
    parser.add_argument("--lift", type=float, default=.19)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if args.audit:
        import json
        with np.load(args.output) as saved:
            print(json.dumps(audit(saved), indent=2))
        raise SystemExit
    data = fixture(args.lower, args.upper, x=args.x, z=args.z, lift=args.lift)
    np.savez(args.output, **data)
    print(evaluate(data))
