"""Single-panel development fixture. Never use its result as a mixed episode."""
import argparse
import numpy as np

from .yam_cloth import Episode
from .yam_footprint import material_metrics
from .yam_policy import fold_corners, fold_near
from .yam_score import strain


def isolate(data):
    """Use the landed towel shape as a new isolated fixture, keeping initial velocity."""
    lo = data["offsets"][-2]
    faces = data["faces"]
    mesh = data["rest"][lo:], faces[faces[:, 0] >= lo]-lo, data["xyz"][-1, lo:]
    episode = Episode(data["command"][-1], [mesh], iterations=int(data["iterations"]))
    episode.cloth.state.particle_qd.assign(data["particle_velocity"][lo:])
    return episode


def isolate_contact(data, index):
    """Keep the gripper state for a diagnostic with one suspended garment.

    The retained garment must be the only one touching the arms. Rebuilding
    the solver changes contact ordering. This fixture cannot certify a transfer.
    """
    lo, hi = data["offsets"][index:index+2]
    faces = data["faces"]
    one = {key: data[key][-1:] for key in Episode.fields}
    one.update(initial=data["initial"][lo:hi], rest=data["rest"][lo:hi],
               faces=faces[(faces[:, 0] >= lo) & (faces[:, 0] < hi)]-lo,
               offsets=np.array([0, hi-lo]), xyz=one["xyz"][:, lo:hi],
               particle_velocity=data["particle_velocity"][lo:hi],
               integration=data["integration"], iterations=data["iterations"],
               detection_gap=data["detection_gap"])
    return Episode.resume(one)


def probe(data, policy):
    live = isolate(data)
    plan = policy(live.observe())
    for dt, target in plan:
        live.move(dt, target)
    trace = live.recording()
    trace.update(isolated_probe=True, policy=policy.__name__)
    return trace


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--old", action="store_true")
    args = parser.parse_args()
    with np.load(args.source) as source:
        data = probe(source, fold_near if args.old else fold_corners)
    np.savez(args.output, **data)
    print(material_metrics(data["xyz"][-1], data["rest"], data["faces"]))
    print(strain(data["xyz"], data["rest"], data["faces"]))
