# E010: from scratch again, with the scorer explained

[E007](E007-autoresearch-all-garments.md) built a four-category library from an empty `work/` and reached `21/32` on Dev; [E007a](E007a-fable-from-r3.md) and [E009](E009-trousers-from-e007a.md) kept refining it and long trousers never passed `1/8`. E009 found that the trouser design had been shaped by a scorer stricter than the competition's, by an agent who did not know what the scorer measured.

**E010** starts over from an empty `work/` with everything E009 produced. Nothing from E007, E007a or E009 is given to the agent.

**Question:** given the exact conditions, the landmark locations, per-trial Dev readings and every demonstration, does a fresh agent build a trouser fold that works on unseen garments, without doing worse on the other three categories?

| | |
|---|---|
| Status | Two rounds complete: `20/32` on Dev, `pant_long` `3/8`, **\$15.86** total. Round 3 not launched. |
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

Run directory: `results/e010-fable-scratch/` (Jobs 49–52, 2026-12-06 and 12-07 UTC).

| Round | Jobs (Practice / Dev) | `work/` commit | Dev overall | `pant_short` | `pant_long` | `top_short` | `top_long` | Unstable | Spend |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Job 49 / Job 50 | `7ee716f` | `15/32` | `8/8` | `0/8` | `1/8` | `6/8` | 0 | \$7.32 |
| 2 | Job 51 / Job 52 | `49b2133` | `20/32` | `8/8` | `3/8` | `2/8` | `7/8` | 0 | \$8.54 |

### Round 1

He used all 48 episodes in 71 minutes. The ledger records 17 zero-step resets (including the fixture survey), four successful organizer replays, and 27 attempts with the agent's code across revisions. The latter folded 3/3 shorts, 4/8 short tops, 3/8 long tops, and 1/8 long trousers. The trouser denominator includes one interrupted attempt. None of the 48 episodes used a same-start retry.

- **Trousers: the same design as E007a.** Step 1 lays the far leg on the near leg; step 2 slides the right arm under the stacked ankles and carries them to the waistband. His notes say the scorer does not need the legs stacked, "but the right arm is the only one that reaches the ankles, so we stack first".
- **Trouser Dev failure: the under leg is not carried.** Condition 4 (`p1–p5`) was missed in 8 of 8 trials, at 3.1–3.5 in six of them, against 4.5 flat. Condition 3 (`p1–p3`) was missed in 6 of 8 (0.78–0.98) and condition 1 in 4 of 8 (1.08–1.73). In the videos (Dev episodes 8 and 12) step 1 leaves a twisted band, not a stack, and step 2 pulls the cuff end over into a wad about half the starting length, with the under leg shoved along the table. Practice episode 47 ends as a neat square and still misses condition 4 at 2.59. The routine is finished by step 240 and holds still for the remaining 360.
- **His own next step is a per-leg fold.** `STATE.md` lists: check from depth that both cuffs rose and re-grasp the one that stayed, "or avoid stacking altogether" and carry each ankle on its own.
- **Short tops: `1/8` on Dev against 4 of 8 in practice.** Classification was correct in all 32 trials. The Dev short tops are a different shape from the practice ones (width ÷ depth about 0.95 against 1.3–1.5). Sleeve ends together (condition 2) was missed in 5 of 7 and right shoulder to hem (condition 3) in 6 of 7.
- **No correction of a near miss.** After the first fold the code repeats a step only if the garment's outline did not shrink; otherwise it holds still to step 600. All 17 failed trials ran to step 600; four of them repeated one step, the rest held still.
- **Official-four scoring confirmed on the simulator.** Practice episode 23 ended `success` with the four official conditions passed and two of the fork's extra three not.

### Harness bug found in round 1

The Dev report's per-trial readings were blank: the bridge cleared the last reading when an episode ended, before the Dev suite read it. Fixed (`final_checks` in `foldkit/bridge.py`, read in `foldkit/eval_suite.py`). Round 1's readings were rebuilt from Job 50's episode log into `round-01-summary.json`, so the round 2 report will show them.

### Changes prepared for round 2

The task prompt now describes garment outcomes and scorer conditions without prescribing a sequence of motions. The researcher can opt into lossless review of a Train attempt or demonstration replay before resetting, inspect any recorded step from all three cameras with raw overhead depth, and compare it with the scored-step timeline. The practice prompt also calls out same-start comparisons followed by fresh-start verification. These changes postdate the round 1 results above.

### Round 2

Ran with the round 1 Dev readings, the fold table removed from `TASK.md`, and attempt review available (`5514f77`). He used all 48 episodes in 91 minutes, 40 of them on long trousers: 9 folds, 10 full-length failures and 20 attempts he ended partway, plus one demonstration replay. He used attempt review (`r.trial(review=True)` three times, `r.record_review()` five times) and made no same-start retries.

- **Trousers: a per-leg fold replaced the stack.** Near cuff carried to its waistband end; far leg pulled toward the robots; far cuff carried to its waistband end. Every grasp holds one leg. His notes list the two-layer pinch as a dead end after four more variants ("one of the two legs is lost in ~80 % of tries").
- **Dev `pant_long` `0/8` to `3/8`,** all three on the second Dev garment (329, 329 and 569 steps). The five failures are near misses: the far cuff lands short of its waistband end in four (1.28, 1.38, 1.70, 2.14) and the near cuff in two (1.10, 1.17). Neither knee condition was missed. In the videos (Dev episodes 8, 9, 12, 13) the sequence is the same in folds and failures; in the failures the last carry stops short and the cuff lies past the waistband.
- **His diagnosis matches the Dev table.** The right arm cannot carry a cuff far enough when the waistband lies beyond about x = −0.19 without bunching the knee; his drag to move the garment first gains only 2–5 cm. His shipped variant scored 1 of 4 in practice, the one before it 2 of 4.
- **Still no correction of a near miss.** One repair pass at most; failures hold still from about step 330.
- **Other categories were left alone.** `top_short` `2/8` and `top_long` `7/8` are unchanged code apart from the retreat after release; the movement from round 1 is within the noise.

Against the targets: `pant_long` `3/8` is one short of `4/8`, and `20/32` is two short of `22/32`. The stop rule does not apply: the stacked design is gone.
