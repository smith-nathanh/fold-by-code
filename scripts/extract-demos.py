"""Pull demonstrations out of LeHome's merged dataset into the replay job's JSON.

Usage: uv run --with pyarrow --with pandas python scripts/extract-demos.py \
           DATA.parquet GARMENT_INFO.json GARMENT KIND OUT.json

The merged dataset lists each garment's 25 demonstrations together, in the
order garment_info.json names the garments. Checked on 2026-11-29 against the
organizers' per-garment datasets for the first two shorts.
"""
import json
import sys

import pyarrow.parquet as pq


def main(data, info, garment, kind, out):
    poses = json.load(open(info))
    first = list(poses).index(garment) * 25
    table = pq.read_table(data, columns=["action", "episode_index"]).to_pandas()
    episodes = []
    for index in range(len(poses[garment])):
        rows = table[table.episode_index == first + index]
        episodes.append({"index": index, "pose": poses[garment][str(index)]["object_initial_pose"],
                         "actions": [[float(x) for x in row] for row in rows.action]})
    json.dump({"garment": garment, "kind": kind, "episodes": episodes}, open(out, "w"))
    print(len(episodes), "demonstrations,", sum(len(e["actions"]) for e in episodes), "frames")


if __name__ == "__main__":
    main(*sys.argv[1:])
