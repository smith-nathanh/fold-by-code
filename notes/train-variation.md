# Train garment variation

Use `--train-variation` with `scripts/autoresearch.py` or `scripts/submit-practice.py` and the [Train pool](../splits/train.json). Both practice harnesses support the same modes. An interrupted local round retains its setting on resume.

| Mode | Fresh Train starts |
|---|---|
| `off` (default) | Original garment, ordinary random pose |
| `pose` | Overall size ±5%, extra XY displacement up to 1 cm per axis, yaw ±5°, an extra 1.5 cm of drop clearance and a 50% chance of swapping materials when a donor is available |
| `shape` | The same changes plus independent ±5% adjustments to torso width and length, sleeve width and length, or waist width, leg length, leg width and taper |

The factors compound. A 5% increase in size and a 5% increase in torso length can produce a change larger than 5%. The material donor comes from the same category in the active Train pool. Fresh starts get deterministic recipes from the source name and seed. A retry, matched comparison or recorded replay keeps the recipe. Replays require compatible settings and source assets. Demonstration requests and [clean controls](../TASK.md#train-variation-and-recognition-checks) restore the original. Rebuilding the cloth can add reset time.

## What changes in simulation

The [loader adapter](../foldkit/train_garment.py) references the original USD asset in a temporary layer before Isaac builds the cloth. The [geometry code](../foldkit/garment_geometry.py) uses the six landmarks to orient the edit. It preserves vertex order, face indices and UVs. It rejects invalid landmarks, flipped or collapsed triangles and excessive local stretching.

For a varied Train garment, each distance threshold is multiplied by the ratio of the new to original rest distance for that pair of landmarks. The simulator still applies the asset's original scale. This preserves relative tolerances at rest. Whether a deformed garment is equally difficult to fold needs physical testing. Dev and Test always use the original meshes and thresholds.

## Train reset checks

The pooled Train harness parks both arms before LeHome switches garments or rebuilds the same garment with a different recipe. This clears the previous targets before LeHome advances physics and caches the initial cloth. An unchanged retry skips the rebuild.

After settling, the [placement check](../foldkit/placement.py) reads the current world-space vertices for every pooled Train start, including original garments and demos. All coordinates must be finite. More than half the vertices must lie within the overhead camera's tabletop footprint and between 10 mm below and 20 mm above the measured table height of 521 mm. Those vertices must span at least 50 mm along both horizontal axes. These limits use the pinned scene's calibration. The agent receives no mesh data.

- A rejected placement or invalid initial joints trigger a fresh simulator and a replay of the same episode, seed, recipe and requested pose. The agent sees only a validated first frame. Replays use wall time and preserve the attempt budget.
- Invalid joints after a command end the attempt as `simulator_unstable`. Remaining commands are discarded. If episodes remain, the next request runs in a fresh simulator.
- The practice supervisor allows three restarts without a usable episode in between. Check `placement_rejected`, `instability` and `sim_restarting` in `episode.jsonl` for the cause. Repeated failures end the session.

## Local validation

Run the [CPU check](../scripts/check-train-variants.py) with a local copy of the LeHome `objects/Challenge_Garment/Release` directory. Only files for the 20 Train IDs are read.

```sh
uv run --locked --with usd-core python scripts/check-train-variants.py /path/to/objects/Challenge_Garment/Release
```

On the [release assets](https://huggingface.co/datasets/lehome/asset_challenge/tree/bea65fd960ad5a1bb3bd3fa77164b28001c08ef9/objects/Challenge_Garment/Release), the check verified 32 extreme combinations per garment (640 total) and reopened 40 generated USD layers. It compared rest points, triangle indices and scale to verify the 14 geometry groups. Shorts and short-sleeved tops each have two groups, with indices 0–2 sharing a mesh and 3–4 sharing another. The other two categories each have five groups. Use `data.split(by="geometry")` to hold out these families in [offline tests](../TASK.md#train-variation-and-recognition-checks).

In an offline check of the frozen E011 classifier, the original clouds from 82 distinct Train placements and uniform ±5% rescaling each yielded 82 correct predictions. Increasing X by 5% and decreasing Y by 5% yielded 78. Decreasing X by 10% and increasing Y by 10% yielded 70. The last case deliberately probes a larger change. These synthetic observations carry their source labels and have no simulated contact or fold outcomes.

## What the first simulator check showed

On December 15, 2026, the four-category Train probe at `88da0c3` reproduced the requested settings and restored the original assets and thresholds on all four demo resets. A short-sleeved shirt attempt produced invalid joints at step 288. The next long-sleeved shirt landed off the table. Replaying the same request produced an on-table garment. Across the other three pairs, median vertex displacement was 4.1–6.6 mm. A matching placement ID identifies the requested setup and does not guarantee identical settled cloth.

The new check rejected the empty table and accepted the other 14 saved starts, including the isolated short-sleeved retry. These captures informed the thresholds. **Live verification is still pending.** Before E012, repeat the four-category probe, force an instability followed immediately by a reset, and compare settled vertices before and after arm parking. Also check the long-sleeved shirt's material rendering after the material-slot warning in the first probe.

## Proposed E012

Start from scratch with the E011 model, budget, demonstrations and unchanged Dev and Test manifests. The following preview submits no job.

```sh
uv run --locked python scripts/autoresearch.py --dry-run \
  --run-dir results/e012-train-variation --harness codex-local \
  --model gpt-6.3-astra --reasoning-effort medium --train-variation shape \
  --train-split splits/train.json --dev-split splits/dev.json \
  --demos results/demos/practice-demos.json --episodes 48 --max-attempts-per-start 3 \
  --train-budget 600 --dev-budget 600 --max-rounds 1
```

Track simulator instability separately. Evaluate any improvement on the unchanged held-out suites. A single comparison with E011 also includes variation between independent coding sessions.
