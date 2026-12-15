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

## Local validation

Run the [CPU check](../scripts/check-train-variants.py) with a local copy of the LeHome `objects/Challenge_Garment/Release` directory. Only files for the 20 Train IDs are read.

```sh
uv run --locked --with usd-core python scripts/check-train-variants.py /path/to/objects/Challenge_Garment/Release
```

On the [release assets](https://huggingface.co/datasets/lehome/asset_challenge/tree/bea65fd960ad5a1bb3bd3fa77164b28001c08ef9/objects/Challenge_Garment/Release), the check verified 32 extreme combinations per garment (640 total) and reopened 40 generated USD layers. It compared rest points, triangle indices and scale to verify the 14 geometry groups. Shorts and short-sleeved tops each have two groups, with indices 0–2 sharing a mesh and 3–4 sharing another. The other two categories each have five groups. Use `data.split(by="geometry")` to hold out these families in [offline tests](../TASK.md#train-variation-and-recognition-checks).

In an offline check of the frozen E011 classifier, the original clouds from 82 distinct Train placements and uniform ±5% rescaling each yielded 82 correct predictions. Increasing X by 5% and decreasing Y by 5% yielded 78. Decreasing X by 10% and increasing Y by 10% yielded 70. The last case deliberately probes a larger change. These synthetic observations carry their source labels and have no simulated contact or fold outcomes.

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

Live validation is pending. Before interpreting an experiment, check in Isaac that all four categories settle on the table, replaying a recipe reproduces the starting garment, switching back to a demo restores the original, and the scorer responds to physical folds. Track simulator instability separately. Evaluate any improvement on the unchanged held-out suites. A single comparison with E011 also includes variation between independent coding sessions.
