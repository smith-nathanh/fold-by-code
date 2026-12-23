"""Persistent three-garment trial. Policy stages operate on observations only."""
import argparse
from pathlib import Path
import numpy as np

from .yam_load import load
from .yam_cloth import Episode
from .yam_second import (
    align_back, brush_sleeves, bundle_stack, centered_stack, clamp_leg, cross_stack,
    deliver_panel, ease_panel, extend_panel, finish_tuck, fold_back, fold_leg, fold_shirt,
    fold_side, gather_leg, grip_stack, high_stack, leg_transfer, lift_lip, lift_side,
    nudge_edge, open_collar, push_left, ridge_stack, roll_lip, seam_fold, settle_stack,
    shirt_transfer, short_nudge, shoulder_stack, sleeve_transfer, spread_waist, square_stack,
    sweep_lip, top_stack, torso_stack, tuck_edge, unfold_hem,
)
from .yam_policy import (
    anchor, center_turn, clear_view, corner, draw_fold, edge_transfer, end_pull, expose_exit,
    fold_corners, fold_near, fold_ready, high_crease, inset_corners, inside_crease,
    lip_crease, narrow_crease, open_heap, outer_crease, press_fold, rotate_panel,
    shallow_crease, side_crease, skim_corner, slide_bundle, smooth, soft_crease,
    stagger_corners, stretch_across, take_crease, tug, wide_corners,
)


def first_transfer(view):
    # Route the gripped material to the centre of the shared region.
    moves = edge_transfer(view, squeeze=True, release=.10)
    for _, cmd in moves[5:]:
        x, y = cmd[0, :2]
        cmd[0, 4] += np.arctan2(-.35, .19)-np.arctan2(-.35-x, y+.30)
        cmd[0, :2] = 0., -.11
    return moves


def high_transfer(view):
    """Give a long hanging panel more clearance across the rim."""
    plan = first_transfer(view)
    for _, cmd in plan[3:5]:
        cmd[0, 2] = .38
    # Start descending only once the hand is past the exit wall.
    cross = plan[4][1].copy()
    cross_x, cross_y = cross[0, :2]
    cross[0, :3] = [-.24, -.084, .378]
    cross[0, 4] += np.arctan2(-.11, .216)-np.arctan2(-.35-cross_x, cross_y+.30)
    return plan[:5]+[(1.9, cross), (1.25, plan[5][1])]+plan[6:]


def draw_down(view, *, finish=-.212):
    """Let the ends touch the table before moving sideways under tension."""
    cmd = view["command"]
    def move(dt, x, z, gap):
        target = cmd.copy()
        target[0, [0, 2, 3, 4]] = [x, z, gap, np.arctan2(-.35-x, .19)-.38]
        return dt, target
    return [move(.8, 0., .218, .001), move(1.65, finish, .052, .001),
            move(.6, finish, .052, .095), move(.8, finish, .19, .095)]


def drape(view):
    prefix = high_transfer(view)[:-3]
    return prefix + draw_down({"command": prefix[-1][1]})


def run(seed, stages=(first_transfer,), iterations=8, *, saved=None, checkpoints=None, latest=None):
    if saved is None:
        episode = load(seed)
        episode.iterations = iterations
        boundaries = [len(episode.frames)]
        names = ["settle"]
    else:
        seed = int(saved["seed"])
        episode = Episode.resume(saved)
        boundaries = list(saved["stage_ends"])
        names = list(saved["stages"])
        if boundaries[-1] != len(episode.frames) or len(names) != len(boundaries):
            raise ValueError("inconsistent stage metadata")
    legacy = bool(saved is not None and "legacy_branch" in saved and saved["legacy_branch"])

    def recording():
        return dict(episode.recording(), seed=seed, stage_ends=boundaries, stages=names,
                    legacy_branch=legacy)

    for policy in stages:
        if policy is end_pull:
            for dt, cmd in expose_exit(episode.observe()):
                episode.move(dt, cmd)
        plan = policy(episode.observe())
        for duration, target in plan:
            print(policy.__name__, duration, target.tolist(), flush=True)
            episode.move(duration, target)
        boundaries.append(len(episode.frames))
        names.append(policy.__name__)
        if checkpoints is not None or latest is not None:
            name = (Path(latest) if latest is not None else
                    Path(checkpoints) / f"{len(names)-1:02d}-{policy.__name__}.npz")
            name.parent.mkdir(exist_ok=True, parents=True)
            tmp = name.with_suffix(".tmp.npz")
            np.savez(tmp, **recording())
            tmp.replace(name)
    return recording()


STAGES = {fn.__name__: fn for fn in (
    nudge_edge, short_nudge, fold_back, fold_side, roll_lip, push_left, align_back,
    first_transfer, high_transfer, drape, end_pull, leg_transfer, gather_leg, clamp_leg,
    shirt_transfer, sleeve_transfer, expose_exit, clear_view, anchor, center_turn, corner,
    skim_corner, open_heap, stretch_across, rotate_panel, smooth, tug, spread_waist,
    ease_panel, extend_panel, fold_ready, fold_near, fold_corners, inset_corners,
    stagger_corners, wide_corners, draw_fold, press_fold, fold_leg, lift_side, unfold_hem,
    open_collar, brush_sleeves, fold_shirt, seam_fold, take_crease, inside_crease,
    high_crease, soft_crease, shallow_crease, lip_crease, narrow_crease, side_crease,
    slide_bundle, outer_crease, deliver_panel, high_stack, square_stack, lift_lip, sweep_lip,
    settle_stack, bundle_stack, torso_stack, centered_stack, ridge_stack, cross_stack,
    grip_stack, shoulder_stack, finish_tuck, tuck_edge, top_stack,
)}


# Reproducible development attempt. Alternative branches cannot be spliced
# into an existing history just because the garment layouts look similar.
FULL_LOAD = (
    end_pull, anchor, skim_corner, smooth, center_turn, fold_ready, fold_near,
    fold_ready, inside_crease, expose_exit, clamp_leg, ease_panel, clear_view,
    fold_leg, clear_view, deliver_panel, expose_exit, sleeve_transfer, clear_view,
    open_collar, clear_view, seam_fold, clear_view, tuck_edge, clear_view,
    finish_tuck, clear_view, centered_stack, push_left, align_back, roll_lip,
    settle_stack, fold_back, settle_stack, short_nudge, settle_stack,
)


def remaining_load(saved):
    names = ["settle"] + [fn.__name__ for fn in FULL_LOAD]
    prefix = list(saved["stages"])
    if (not prefix or prefix != names[:len(prefix)] or saved.get("legacy_branch", False)
            or saved.get("isolated_probe", False)):
        raise ValueError("expected an exact full-load checkpoint prefix")
    if len(prefix) == len(names):
        raise ValueError("all stages already attempted")
    return FULL_LOAD[len(prefix)-1:]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    snapshots = parser.add_mutually_exclusive_group()
    snapshots.add_argument("--checkpoints", type=Path)
    snapshots.add_argument("--rolling", action="store_true",
                           help="keep only the latest completed stage at the output path")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--settle-only", action="store_true")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--from-settled")
    source.add_argument("--resume")
    parser.add_argument("--then", nargs="+", choices=sorted(STAGES), default=[])
    carry = parser.add_mutually_exclusive_group()
    carry.add_argument("--high", action="store_true")
    carry.add_argument("--drape", action="store_true")
    carry.add_argument("--pull", action="store_true")
    carry.add_argument("--full", action="store_true",
                       help="attempt the complete development load, optionally resuming its prefix")
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument("--spread", action="store_true")
    layout.add_argument("--stretch", action="store_true")
    args = parser.parse_args()
    if args.rolling and (not args.full or not args.output.endswith(".npz")):
        parser.error("--rolling expects --full and a .npz output path")
    latest = args.output if args.rolling else None
    if args.full and (args.then or args.spread or args.stretch or args.settle_only):
        parser.error("--full supplies its own stage sequence")
    if args.resume and (args.high or args.drape or args.pull or args.settle_only or args.spread or args.stretch):
        parser.error("continue an existing episode using --resume followed by --then")
    if args.settle_only and args.then:
        parser.error("cannot append stages to settle-only mode")
    extra = tuple(STAGES[name] for name in args.then)
    if args.resume:
        if not extra and not args.full:
            parser.error("--resume needs at least one stage in --then")
        with np.load(args.resume) as saved:
            data = run(None, remaining_load(saved) if args.full else extra,
                       saved=saved, checkpoints=args.checkpoints, latest=latest)
        if latest is None:
            np.savez(args.output, **data)
        raise SystemExit
    if args.full:
        stages = FULL_LOAD
    elif args.pull:
        stages = (end_pull,)
    elif args.drape:
        stages = (drape,)
    elif args.high:
        stages = (high_transfer,)
    else:
        stages = (first_transfer,)
    if args.spread or args.stretch:
        if args.settle_only:
            parser.error("cannot spread in settle-only mode")
        stages += (clear_view, stretch_across if args.stretch else open_heap)
    stages += extra
    if args.from_settled:
        with np.load(args.from_settled) as saved:
            if list(saved["stages"]) != ["settle"] or args.settle_only:
                parser.error("expected a settled load before the first action")
            data = run(None, stages, saved=saved, checkpoints=args.checkpoints, latest=latest)
    else:
        data = run(args.seed, () if args.settle_only else stages, args.iterations,
                   checkpoints=args.checkpoints, latest=latest)
    if latest is None:
        np.savez(args.output, **data)
