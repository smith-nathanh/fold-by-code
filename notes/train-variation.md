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

On the [release assets](https://huggingface.co/datasets/lehome/asset_challenge/tree/bea65fd960ad5a1bb3bd3fa77164b28001c08ef9/objects/Challenge_Garment/Release), the check verified 32 extreme combinations per garment (640 total). It reopened 65 generated USD layers, including one candidate at 10% per garment and five additional narrow shirts. It compared rest points, triangle indices and scale to verify the 14 geometry groups. Shorts and short-sleeved tops each have two groups, with indices 0–2 sharing a mesh and 3–4 sharing another. The other two categories each have five groups. Use `data.split(by="geometry")` to hold out these families in [offline tests](../TASK.md#train-variation-and-recognition-checks).

In an offline check of the frozen E011 classifier, the original clouds from 82 distinct Train placements and uniform ±5% rescaling each yielded 82 correct predictions. Increasing X by 5% and decreasing Y by 5% yielded 78. Decreasing X by 10% and increasing Y by 10% yielded 70. The last case deliberately probes a larger change. These synthetic observations carry their source labels and have no simulated contact or fold outcomes.

## What the first simulator check showed

On December 15, 2026, the four-category Train probe at `88da0c3` reproduced the requested settings and restored the original assets and thresholds on all four demo resets. A short-sleeved shirt attempt produced invalid joints at step 288. The next long-sleeved shirt landed off the table. Replaying the same request produced an on-table garment. Across the other three pairs, median vertex displacement was 4.1–6.6 mm. A matching placement ID identifies the requested setup and does not guarantee identical settled cloth.

The new check rejected the empty table and accepted the other 14 saved starts, including the isolated short-sleeved retry. These captures informed the thresholds.

On December 16, 2026, the Train rerun at `d734250` reproduced all 47,604 settled vertices across the four replay pairs. The short-sleeved attempt still became unstable at step 287. Isaac restarted and the long-sleeved shirt landed on the table. Recovery also worked for an injected invalid joint reading and the archived off-table measurement. The long-sleeved variant retained its original blue trim during the texture swap. These checks used frozen E011 code.

## E012 shape coverage

**For a future simulator check, include deliberately narrower shirts within ±10%.** Keep yaw at ±5° and overall size at ±5%. The existing `shape` mode remains at ±5% for every factor so archived starts can still be replayed.

In [E012](../experiments/E012-train-variation.md), the 17 distinct short-sleeved Train starts with robot actions had overhead width-to-length ratios of 0.951–1.309. In each Dev round, six of the eight short-sleeved starts measured below 0.95. These were repeated poses of two Dev shirts. Round 2 folded four of those six. The measurements show a coverage gap but cannot establish why a fold failed.

The local check used only Train meshes. For each of the 20 garment IDs it drew the same 200 seeds (401–600) at each range. It held size and yaw fixed between comparisons and scaled the four independent proportion changes. The separate extreme check combined both endpoints of size and all four proportions. Rejected meshes are excluded from ratio counts.

| Proportion range | Rejected extremes, all garments | Rejected random draws, all garments | Random short shirts below 0.95 | Below 0.90 |
|---|---:|---:|---:|---:|
| ±5% | 0/640 | 0/4,000 | 0/1,000 | 0/1,000 |
| ±10% | 0/640 | 0/4,000 | 70/1,000 | 7/1,000 |
| ±15% | 172/640 | 39/4,000 | 123/967 | 49/967 |

When the same 17 E012 short-shirt recipes were projected again with doubled proportion changes, three fell below 0.95 and none below 0.90. At the original range none fell below 0.95. The 15% check was offline only and retained the face and edge distortion checks. It rejected one of those 17 recipes.

**Changing dimensions together reached narrower shapes more reliably.** The check reduced torso width and sleeve length by the same fraction and increased torso length by that fraction. It kept sleeve width and overall size unchanged. The ranges below cover all 11 integer yaw offsets from −5° to +5°.

| Coordinated change | Short-shirt IDs 0–2 | Short-shirt IDs 3–4 |
|---|---:|---:|
| 5% | 0.936–0.943 | 1.188–1.230 |
| 7.5% | 0.893–0.898 | 1.146–1.186 |
| 10% | 0.852–0.856 | 1.104–1.142 |

**Limits.** The estimate projects the mesh from above at the requested yaw before the cloth drops. It uses the same 0.6th and 99.4th percentile spans as the policy. Camera sampling, release tilt and settling can change the result. On the 17 archived short-shirt starts the mean absolute difference from measured depth was 0.031 and the maximum was 0.083. On long trousers the mean difference was 0.197. A simulator check should measure the settled silhouettes and stability before relying on these shapes for training. The coverage check used no Test data.

To reproduce the JSON report, pass the Train `experience/` directories from jobs 15 and 17. Omit `--experience` for the independent sweep alone.

```sh
uv run --locked --with usd-core python scripts/check-train-variants.py \
  /path/to/objects/Challenge_Garment/Release --coverage \
  --experience results/laundry-practice-20261217T0308Z-job-15/practice-*/experience \
               results/laundry-practice-20261217T1205Z-job-17/practice-*/experience
```

## E012 launch preview

See the [E012 goal and evaluation plan](../experiments/E012-train-variation.md). This previews the original first round in a fresh run directory and submits no job.

```sh
uv run --locked python scripts/autoresearch.py --dry-run \
  --run-dir results/e012-preview --harness codex-local \
  --model gpt-6.3-astra --reasoning-effort medium --train-variation shape \
  --train-split splits/train.json --dev-split splits/dev.json \
  --demos results/demos/practice-demos.json --episodes 48 --max-attempts-per-start 3 \
  --train-budget 600 --dev-budget 600 --max-rounds 1
```

Track simulator instability separately. Evaluate any improvement on the unchanged held-out suites. A single comparison with E011 also includes variation between independent coding sessions.
