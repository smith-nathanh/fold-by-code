"""Pull demonstrations out of LeHome's merged dataset into JSON.

One garment, for the replay job (foldkit.demo_replay):
    uv run --with pyarrow --with pandas python scripts/extract-demos.py \
        DATA.parquet GARMENT_INFO.json GARMENT KIND OUT.json

Every practice garment of one kind, for practice sessions (submit-practice.py --demos):
    uv run --with pyarrow --with pandas python scripts/extract-demos.py --pool \
        DATA.parquet GARMENT_INFO.json KIND splits/train.json OUT.json [PER_GARMENT]

--pool adds KIND to OUT.json, keeping the kinds already there, so run it once
per kind. PER_GARMENT (default 5) limits how many of each garment's
demonstrations are kept. Only garments named in the train split are written.

The merged dataset lists each garment's 25 demonstrations together, in the
order garment_info.json names the garments. Checked on 2026-11-29 against the
organizers' per-garment datasets for the first two shorts.
"""
import json
from pathlib import Path
import sys

import pyarrow.parquet as pq


def episodes_of(table, poses, garment, limit=None):
    first = list(poses).index(garment) * 25
    episodes = []
    for index in range(len(poses[garment]))[:limit]:
        rows = table[table.episode_index == first + index]
        episodes.append({"index": index, "pose": poses[garment][str(index)]["object_initial_pose"],
                         "actions": [[float(x) for x in row] for row in rows.action]})
    return episodes


def load(data, info):
    return (pq.read_table(data, columns=["action", "episode_index"]).to_pandas(),
            json.load(open(info)))


def main(data, info, garment, kind, out):
    table, poses = load(data, info)
    episodes = episodes_of(table, poses, garment)
    json.dump({"garment": garment, "kind": kind, "episodes": episodes}, open(out, "w"))
    print(len(episodes), "demonstrations,", sum(len(e["actions"]) for e in episodes), "frames")


def pool(data, info, kind, split, out, per_garment=5):
    table, poses = load(data, info)
    garments = json.load(open(split))["garments"][kind]
    missing = [g for g in garments if g not in poses]
    if missing:
        raise SystemExit(f"{info} has no demonstrations for {missing}")
    merged = json.loads(Path(out).read_text()) if Path(out).exists() else {}
    merged[kind] = {g: [{"pose": e["pose"], "actions": e["actions"]}
                        for e in episodes_of(table, poses, g, int(per_garment))] for g in garments}
    Path(out).write_text(json.dumps(merged))
    lengths = [len(e["actions"]) for found in merged[kind].values() for e in found]
    print(kind, len(lengths), "demonstrations for", len(garments), "garments,",
          min(lengths), "to", max(lengths), "steps")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--pool"]:
        pool(*sys.argv[2:])
    else:
        main(*sys.argv[1:])
