# E010: from scratch again, with the scorer explained

[E007](E007-autoresearch-all-garments.md) built a four-category library from an empty `work/` and reached `21/32` on Dev; [E007a](E007a-fable-from-r3.md) and [E009](E009-trousers-from-e007a.md) kept refining it and long trousers never passed `1/8`. E009 found that the trouser design had been shaped by a scorer stricter than the competition's, by an agent who did not know what the scorer measured.

**E010** starts over from an empty `work/` with everything E009 produced. Nothing from E007, E007a or E009 is given to the agent.

**Question:** given the exact conditions, the landmark locations, per-trial Dev readings and every demonstration, does a fresh agent build a trouser fold that works on unseen garments, without doing worse on the other three categories?

| | |
|---|---|
| Status | Round 1 complete: `15/32` on Dev, `pant_long` `0/8`, **\$7.32**. Round 2 not yet launched. |
| Code | `9d19c89` |
| Researcher | `claude-fable-5-2` (medium reasoning), `rho-agent` |
| Verifier | Zero-shot `python -m work.fold` on `splits/dev.json` (32 trials, 8 per category, 600-step cap, no model cost) |
| Starting state | Empty `work/` |
| Practice round | 48 episodes × 600 steps across all 20 practice garments, max 3 retries per start, \$15/round cap |
| Demonstrations | 500: all 25 for each practice garment (`results/demos/practice-demos.json`) |
| Rounds | One at a time, reviewed before the next; \$40 total cap |

## What is different from E007

E007 is the comparison: same model, same splits, same empty start.

| | E007 | E010 |
|---|---|---|
| Long-trouser scoring | 7 conditions (4 official + 3 added by the simulator fork) | the official 4 |
| What the agent knows about the scorer | "a few landmarks", "flat, compact rectangle" | exact conditions per category, landmark locations, plain-terms summary |
| Scorer readings in practice | none | `obs["fold_checks"]`, distance ÷ threshold per condition |
| Dev feedback | scores | scores plus every failed trial's reading on every condition |
| Demonstrations | none | 500, replayable in practice and readable without using an episode |
| Whole-attempt runs in practice | hand-written loops | `r.trial(...)` |
| Practice episodes per round | 32 | 48 |
| Shipped code must match what ran on the simulator | no | yes (work guard, added after E007a) |
| Promote / revert between rounds | yes | no; each round continues from the last, and he sees his scores |

Because several things changed at once, E010 can show whether the package helps, not which part of it did.

## Launch

```bash
uv run python scripts/autoresearch.py --run-dir results/e010-fable-scratch --train-split splits/train.json --dev-split splits/dev.json --demos results/demos/practice-demos.json --episodes 48 --max-rounds 1 --max-cost-per-round 15 --max-total-cost 40
```

Later rounds: the same command with `--max-rounds` raised by one.

`results/demos/` is not in git. To rebuild the file, download `data/chunk-000/file-000.parquet` and `meta/garment_info.json` from each `*_merged` folder of `lehome/dataset_challenge_merged` and run `scripts/extract-demos.py --pool ... 25` once per category.

## What counts as success

| Measure | E007 round 1 | E007 best | E007a best | E010 target |
|---|---:|---:|---:|---:|
| Dev overall | `20/32` | `21/32` | `22/32` | `22/32` or better |
| `pant_long` | `0/8` | `0/8` (`1/8` once) | `1/8` | `4/8` or better |

- **Success:** `pant_long` at `4/8` or better with the overall score at `22/32` or better, in any round.
- **Stop early:** after round 2, if `pant_long` is still `0–1/8` and his notes show the stacked-legs, single-pinch design, stop. E009 showed that design does not improve with tuning.
- **Read before the score, each round:** whether the trouser fold handles each leg separately; whether `work/fold.py` uses its remaining steps to correct a near miss; which condition the Dev table shows as most often missed.

## Limits on what the result will mean

- **Dev is noisy.** Unchanged tops code has scored between `9/16` and `13/16`. A category moving by two or three trials is not evidence. `pant_long` going from `1/8` to `4/8` or more would be; `1/8` to `2/8` would not.
- **Round 1 may score below E007a** even with a better design: he is rebuilding perception, grasping and four folds in one session.
- **Shorts and tops demonstrations were sampled, not all replayed.** 10 of 11 sampled replays folded (Jobs 45–48), at least two of three in every category.

## Results

Run directory: `results/e010-fable-scratch/` (Jobs 49–50, 2026-12-06 UTC).

| Round | Jobs (Practice / Dev) | `work/` commit | Dev overall | `pant_short` | `pant_long` | `top_short` | `top_long` | Unstable | Spend |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Job 49 / Job 50 | `7ee716f` | `15/32` | `8/8` | `0/8` | `1/8` | `6/8` | 0 | \$7.32 |

### Round 1

He used all 48 episodes in 71 minutes and rebuilt perception, a grasp primitive and four folds. Practice folds with any version of the code: `pant_short` 4 of 4, `top_short` 5 of 9, `top_long` 4 of 9, `pant_long` 2 of 9.

- **Trousers: the same design as E007a.** Step 1 lays the far leg on the near leg; step 2 slides the right arm under the stacked ankles and carries them to the waistband. His notes say the scorer does not need the legs stacked, "but the right arm is the only one that reaches the ankles, so we stack first".
- **Trouser Dev failure: one ankle never moves.** Condition 4 (`p1–p5`) was missed in 8 of 8 trials, at 3.1–3.5 in six of them, which is the flat-garment value. Condition 3 (`p1–p3`) was missed in 6 of 8 (0.78–0.98) and condition 1 in 4 of 8 (1.08–1.73). In practice he saw the same thing on garments 1–3 and changed the grasp three times.
- **His own next step is a per-leg fold.** `STATE.md` lists: check from depth that both cuffs rose and re-grasp the one that stayed, "or avoid stacking altogether" and carry each ankle on its own.
- **Short tops: `1/8` on Dev against 5 of 9 in practice.** Classification was correct in all 32 trials. The Dev short tops are a different shape from the practice ones (width ÷ depth about 0.95 against 1.3–1.5). Sleeve ends together (condition 2) was missed in 5 of 7 and right shoulder to hem (condition 3) in 6 of 7.
- **No correction of a near miss.** After the first fold the code repeats a step only if the garment's outline did not shrink; otherwise it holds still to step 600. All 17 failed trials ran to step 600; four of them repeated one step, the rest held still.
- **Official-four scoring confirmed on the simulator.** Practice episode 23 ended `success` with the four official conditions passed and two of the fork's extra three not.

### Harness bug found in round 1

The Dev report's per-trial readings were blank: the bridge cleared the last reading when an episode ended, before the Dev suite read it. Fixed (`final_checks` in `foldkit/bridge.py`, read in `foldkit/eval_suite.py`). Round 1's readings were rebuilt from Job 50's episode log into `round-01-summary.json`, so the round 2 report will show them.
