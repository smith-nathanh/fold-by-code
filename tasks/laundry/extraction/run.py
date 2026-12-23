"""CPU-only runner for the YAM extraction benchmark. Never import policy code here."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import hashlib
import inspect
import json
import multiprocessing
from pathlib import Path
import tempfile
import time

import numpy as np

from ..fidelity.eligibility import current_status, qualified
from .feedback import replay
from .policy import HERE, MAX_MOVES, MAX_PLANS, MAX_TICKS, PolicyError, decide, preflight, validate
from .worker import pack

VERSION = "yam-extraction-v1"


def manifest():
    loads = json.loads((HERE/"loads.json").read_text())
    seeds = loads["practice"]+loads["test"]
    if (len(loads["practice"]) != 100 or len(loads["test"]) != 20
            or len(set(seeds)) != 120 or not all(type(s) is int for s in seeds)):
        raise ValueError("invalid or overlapping split")
    return loads


def starter():
    from ..yam_policy import edge_transfer, pick
    return ("import numpy as np\n\n"+inspect.getsource(pick)+"\n"+inspect.getsource(edge_transfer)
            +"\ndef act(view, step):\n"
            +"    return [] if step else edge_transfer(view, squeeze=True, release=.16)\n")


def digest(source):
    return hashlib.sha256(source.encode()).hexdigest()


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def rollout(episode, source, samples, directory):
    from PIL import Image
    moves = ticks = 0
    for step in range(MAX_PLANS):
        view = episode.observe()
        if step == 0:
            Image.fromarray(view["cameras"][0].rgb).save(directory/"start.png")
            if samples:
                np.savez_compressed(directory/"start.npz", **pack(view))
        plan = validate(decide(source, view, step), moves, ticks)
        if not plan:
            break
        if samples:
            np.savez_compressed(samples/f"{step:02d}.npz", **pack(view),
                                ticks=[n for n, _ in plan], targets=[cmd for _, cmd in plan])
        for n, cmd in plan:
            try:
                episode.move(n/500, cmd)
            except ValueError as exc:
                raise PolicyError(f"move {moves}: {exc}") from exc
            ticks += n
            moves += 1
        if moves == MAX_MOVES or ticks == MAX_TICKS:
            break
    episode.move(.2, episode.command.copy())
    Image.fromarray(episode.observe()["cameras"][0].rgb).save(directory/"end.png")
    return dict(moves=moves, ticks=ticks)


def trial(directory, split, index, source):
    from ..yam_drop import settle
    started = time.monotonic()
    loads = manifest()[split]
    if type(index) is not int or not 0 <= index < len(loads):
        raise ValueError("load outside split")
    seed = loads[index]
    if len(source.encode()) > 65536:
        raise ValueError("policy source exceeds 64 KiB")
    directory.mkdir(parents=True, exist_ok=False)
    (directory/"policy.py").write_text(source)
    report = dict(benchmark=VERSION, split=split, index=index, seed=seed,
                  policy_sha256=digest(source), success=False, candidate=False, demo=False)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        samples = Path(tmp)/"samples" if split == "practice" else None
        if samples:
            samples.mkdir()
        episode = settle(seed, 8)
        try:
            report.update(rollout(episode, source, samples, directory))
        except (PolicyError, FloatingPointError) as exc:
            report["error"] = str(exc)
        finish_trial(directory, report, episode.recording(), samples)
    report["wall_seconds"] = round(time.monotonic()-started, 2)
    save(directory/"score.json", report)
    return report


def finish_trial(directory, report, data, samples):
    from .score import score
    metadata = {k:report[k] for k in ("benchmark", "split", "index", "seed", "policy_sha256")}
    path = directory/"trajectory.npz"
    np.savez(path, **data, **metadata)
    report["trajectory_sha256"] = checksum(path)
    if "error" in report:
        return
    if report["split"] == "practice":
        replay(data, directory/"replay.jpg")
    report.update(score(data))
    if report["split"] == "practice" and report["success"] and samples and report["moves"]:
        report["candidate"] = True
        report["demo"] = qualified(report)
        samples.rename(directory/("demo" if report["demo"] else "candidate"))


def freeze(directory, source, split, ids):
    config = dict(benchmark=VERSION, split=split, indices=ids, policy_sha256=digest(source),
                  loads_sha256=digest((HERE/"loads.json").read_text()))
    if directory.exists():
        if (json.loads((directory/"config.json").read_text()) != config or
                (directory/"policy.py").read_text() != source):
            raise ValueError("run already exists with a different schedule or policy")
    else:
        directory.mkdir(parents=True)
        (directory/"policy.py").write_text(source)
        save(directory/"config.json", config)
    return config


def check_row(r, split, index, policy_sha256):
    if (r["policy_sha256"] != policy_sha256 or r["index"] != index
            or r["split"] != split or r["seed"] != manifest()[split][index]
            or r["benchmark"] != VERSION or type(r["success"]) is not bool):
        raise ValueError("mismatched result")


def run_one(directory, split, i, source):
    folder = directory/f"{i:03d}"
    if (folder/"score.json").exists():
        r = json.loads((folder/"score.json").read_text())
    else:
        # Resume the same frozen policy after an infrastructure interruption.
        if folder.exists():
            folder.rename(directory/f"{i:03d}.partial-{len(list(directory.glob('*.partial-*')))}")
        r = trial(folder, split, i, source)
    check_row(r, split, i, digest(source))
    return current_status(r)


def batch(directory, source, split, ids, workers=1):
    if (not ids or len(set(ids)) != len(ids) or split not in ("test", "practice")
            or not all(type(i) is int and 0 <= i < len(manifest()[split]) for i in ids)
            or (split == "test" and ids != list(range(20)))):
        raise ValueError("invalid schedule")
    config = freeze(directory, source, split, ids)
    counts = dict(separated=0, controlled=0, success=0, candidate=0, demo=0, error=0)

    def record(r, completed):
        for key in counts:
            counts[key] += int(bool(r.get(key)))
        summary = dict(config, completed=completed, planned=len(ids), **counts)
        save(directory/"summary.json", summary)
        print(f"{completed}/{len(ids)} load {r['index']} success={r['success']} totals={counts}",
              flush=True)
        return summary

    with (directory/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if workers == 1:
            for n, i in enumerate(ids, 1):
                summary = record(run_one(directory, split, i, source), n)
        else:
            with ProcessPoolExecutor(max_workers=min(workers, len(ids)),
                                     mp_context=multiprocessing.get_context("spawn")) as pool:
                jobs = [pool.submit(run_one, directory, split, i, source) for i in ids]
                for n, job in enumerate(as_completed(jobs), 1):
                    summary = record(job.result(), n)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["starter", "practice", "test"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1, help="parallel CPU trials")
    parser.add_argument("--policy", type=Path, help="default is the raised edge baseline")
    parser.add_argument("--indices", type=int, nargs="+", help="practice IDs only, default 0")
    args = parser.parse_args()
    if args.mode == "starter":
        with args.output.open("x") as out:
            out.write(starter())
        return
    if args.mode == "test" and args.indices:
        parser.error("the frozen test always runs all 20 once")
    ids = args.indices or ([0] if args.mode == "practice" else list(range(20)))
    if len(set(ids)) != len(ids) or not all(0 <= i < len(manifest()[args.mode]) for i in ids):
        parser.error("expected distinct, in-range IDs")
    source = args.policy.read_text() if args.policy else starter()
    if args.workers < 1:
        parser.error("workers must be positive")
    preflight()
    batch(args.output, source, args.mode, ids, args.workers)


if __name__ == "__main__":
    main()
