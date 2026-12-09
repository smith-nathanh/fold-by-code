# E010: from scratch again, with the scorer explained

[E007](E007-autoresearch-all-garments.md) built a four-category library from an empty `work/` and reached `21/32` on Dev; [E007a](E007a-fable-from-r3.md) and [E009](E009-trousers-from-e007a.md) kept refining it and long trousers never passed `1/8`. E009 found that the trouser design had been shaped by a scorer stricter than the competition's, by an agent who did not know what the scorer measured.

**E010** starts over from an empty `work/` with everything E009 produced. Nothing from E007, E007a or E009 is given to the agent.

**Question:** given the exact conditions, the landmark locations, per-trial Dev readings and every demonstration, does a fresh agent build a trouser fold that works on unseen garments, without doing worse on the other three categories?

| | |
|---|---|
| Status | Five rounds scored. Round 5 is E010’s best at **25/32 on Dev**, including **7/8 long trousers**. Round 6 paused during practice. Model spend is **\$31.88 of \$40**. |
| Harness code | Started at `9d19c89`. Round 5 used `75c0080` and round 6 used `3a6aad4`. |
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

These baselines use the scores recorded at the time. In E007 round 2 (Job 20), seven of eight long-trouser starts met all four official conditions at step 299. Rescoring those archived trajectories gives **28/32** overall. The original seven-condition scorer recorded **21/32**.

- **Success:** `pant_long` at `4/8` or better with the overall score at `22/32` or better, in any round.
- **Stop early:** after round 2, if `pant_long` is still `0–1/8` and his notes show the stacked-legs, single-pinch design, stop. E009 showed that design does not improve with tuning.
- **Read before the score, each round:** whether the trouser fold handles each leg separately; whether `work/fold.py` uses its remaining steps to correct a near miss; which condition the Dev table shows as most often missed.

## Limits on what the result will mean

- **Dev is noisy.** Unchanged tops code has scored between `9/16` and `13/16`. A category moving by two or three trials is not evidence. `pant_long` going from `1/8` to `4/8` or more would be; `1/8` to `2/8` would not.
- **Round 1 may score below E007a** even with a better design: he is rebuilding perception, grasping and four folds in one session.
- **Dev is a validation set, not a held-out one.** He receives his Dev scores and readings every round and, from round 4, everything his program printed there. The sealed Test split (`splits/test.json`) is the generalisation measure and has not been run for E010.
- **Shorts and tops demonstrations were sampled, not all replayed.** 10 of 11 sampled replays folded (Jobs 45–48), at least two of three in every category.

## Results

The local run directory is `results/e010-fable-scratch/`. Jobs 49–59 ran December 6–9, 2026 (UTC). The commit column refers to the agent’s policy repository inside `work/`.

| Round | Jobs (Practice / Dev) | `work/` commit | Dev overall | `pant_short` | `pant_long` | `top_short` | `top_long` | Unstable | Spend |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Job 49 / Job 50 | `7ee716f` | `15/32` | `8/8` | `0/8` | `1/8` | `6/8` | 0 | \$7.32 |
| 2 | Job 51 / Job 52 | `49b2133` | `20/32` | `8/8` | `3/8` | `2/8` | `7/8` | 0 | \$8.54 |
| 3 | Job 53 / Job 54 | `9ab22df` | `22/32` | `8/8` | `6/8` | `2/8` | `6/8` | 0 | \$3.93 |
| 4 | Job 55 / Job 56 | `3552c97` | `18/32` | `8/8` | `2/8` | `1/8` | `7/8` | 5 | \$4.12 |
| **5** | **Job 57 / Job 58** | `41200bc` | **25/32** | 8/8 | **7/8** | 4/8 | 6/8 | 2 | \$4.29 |
| 6 (partial) | Job 59 / — | `e948749` | Unscored | — | — | — | — | — | \$3.68 |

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

### Round 3

Same setup as round 2. He used 32 of 48 episodes in 86 of 142 minutes and \$3.93 of \$15, and stopped saying "time and spend ran out". Neither had: he cannot see his spend, and E009 round 1 ended the same way. The simulator stalled on reset twice (121 s each) and restarted.

- **He worked on tops first this time.** 14 short-top attempts (11 folds), 7 long-top (3), 7 long-trouser (1), 1 shorts (1), plus three zero-step resets. The tops body fold now overshoots and comes back so the hem is laid forward, the long/short classifier also uses how much of its bounding box the cloth fills, and a missed sleeve or one-sided body fold is redone once.
- **Trousers: the cuff is now grasped from the robot side, not from the cuff end.** His note: with the old grasp no drop point brought the ankle within threshold without bunching the knee. In practice this folded 1 of 7 and he reported trousers as "still weak".
- **Dev `pant_long` `3/8` to `6/8`, three of four on each Dev garment.** One failure is a cuff short at 1.45 with everything else passing. The other (Dev episode 11) is a wad: the two-arm sideways drag crumples the garment before the leg folds start, and both knee conditions end far below threshold (0.41, 0.17). Dev episode 9 shows the same sequence without the drag folding cleanly by step 329.
- **Dev `top_short` stayed at `2/8` against 11 of 14 in practice.** Right shoulder to hem (condition 3) was missed in 4 of 6 and sleeve ends together (condition 2) in 3 of 6. In Dev episode 16 the body fold leaves one side of the hem behind and the garment then lies untouched from about step 300. The practice-to-Dev gap on short tops is unchanged since round 1.
- **`top_long` `6/8`,** both failures on sleeve ends together (2.08, 2.13).
- **Near-miss correction is partial.** Tops now get one repair; all ten failed trials still ran to step 600.

Against the targets: `pant_long` `6/8` (target `4/8`) and `22/32` (target `22/32`). Trousers went `0/8`, `3/8`, `6/8` over three rounds, each with a design change visible in the videos, which is more than the run-to-run variation seen on unchanged code. The overall score only equals E007a's best, because short tops are `2/8` here against `6–8/8` there.

### Changes prepared for round 4

The Dev report showed only the last two lines each failed trial printed. From round 4 he receives `DEV_OUTPUT.md`: the complete output of `python -m work.fold` for every Dev trial, folded or not, with failed trials numbered as in the report. The suite now keeps up to 20,000 characters per trial (was the last 2,000). On the round 3 short tops this output shows the body fold ending 0.22–0.28 deep on the failures against 0.18–0.20 on the folds, and his body-fold repair check finding nothing to redo on every failed trial.

### Round 4

First round with `DEV_OUTPUT.md`. He searched it in his first two minutes, returned to it twice, and cited values from it for one change. He used 22 of 48 episodes in 57 of 142 minutes and spent \$4.12 of \$15. Two episodes were zero-step resets. The other 20 were attempts on short tops (15 attempts, 11 folds), long tops (2), long trousers (2), and shorts (1).

- **He changed the grasp in the shared pick-and-place routine.** He concluded that a gripper sliding under cloth near its own base stops 3–5 cm short of the grasp point, reproduced it on a practice garment, and made the routine measure the shortfall and push further before closing. It applies to every category. Episodes 17–21 ran the final control code (`423fe94b0e`). It folded two short tops, one long top, one pair of long trousers and one pair of shorts.
- **Dev fell from `22/32` to `18/32`.** `top_short` `1/8`, `pant_long` `2/8`, `top_long` `7/8`, `pant_short` `8/8`.
- **Five short-top trials ended `simulator_unstable` at steps 230–237,** each during the body-fold grasp with the new push active (his output ends "short of G by ...: pushing on"). The bridge ends a trial this way when a joint reading is non-finite or out of range. Rounds 1–3 had none, and none occurred in practice. In the video (Dev episode 16) both sleeves fold in and the trial stops as the arms close on the hem.
- **Trousers lost the far knee.** Condition 3 (`p1–p3`) was missed in 5 of 6 failures at 0.82–0.86; it was missed once in round 3. Dev episode 10 ends as a neat square that fails on that reading alone. The push runs on every trouser grasp.
- On the same five short-top starts in round 3, four trials had exhausted their step budgets and one had folded. The new instability therefore cost one previously successful short-top fold. Four previously successful long-trouser starts also failed in round 4. This round changed both the policy and the Dev feedback, so it cannot isolate the effect of either.

Round 5 inherited the round 4 library. Its opening report showed both commits, their scores and how many previously successful Dev starts each category had lost.

### Round 5

The agent tested the shared grasp on the bare table. At the old slide height the gripper stopped 31 mm short. Raising the commanded height by 8 mm brought it within 2 mm of the target. He changed the slide to lift slightly when the gripper pressed into the table. For long trousers, he carried each cuff directly toward its own end of the waistband and adjusted how the arm approached a nearby cuff. Two Train placements where the previous revision had failed both folded in 239 steps on retry.

The final code folded **10 of 11 Train placements**. Those two retries were its only long-trouser trials before Dev. On Dev it folded **7/8 long trousers**, up from 2/8 in round 4. Shorts held at 8/8, short tops rose from 1/8 to 4/8 and long tops fell from 7/8 to 6/8. Two trials ended with simulator instability, one short top and one long top. The median successful fold took 239 steps.

Practice ended after 20 of 48 episodes. Four different garment changes timed out before their first frame. The first three recovered, but the fourth exhausted the session-wide restart limit. The agent had spent \$4.29 of its \$15 cap. For round 6 the harness restored the 120-second reset timeout and replenished the restart allowance after each usable episode.

### Round 6 (practice interrupted)

Job 59 started from `41200bc`. The agent changed how the arms approached the hem and added a second body-fold attempt when a top still measured close to its original length. Across revisions, 13 of 21 completed policy trials folded. Nine other episodes ended in resets. The final code folded **5 of 6 Train trials**, including two long trousers, two long tops and one short top. The shorts trial reached 600 steps.

The model provider stopped the session for insufficient API credit after **30 of 48 practice episodes** and **\$3.68** of model spend. The simulator required zero restarts. The harness verified and saved the policy at `e948749`. Dev evaluation never started, so **25/32 from round 5 remains E010’s latest score**.

**Continuation options.** A fresh agent session can inherit job 59’s policy, Git history and practice logs by passing `results/laundry-practice-20261209T1815Z-job-59/practice-20261209T181730Z/work` as `--prior-work` to the practice launcher. Continuing the same round leaves **18 episodes and \$8.12**. A standard retry through the experiment runner starts from round 5’s scored policy in `results/e010-fable-scratch/current/`. The experiment is paused pending API credit.

### Open questions

- Round 5’s final code folded all five short-top Train garments and four of eight short-top Dev starts. Round 6’s changes to the top fold still need a Dev evaluation.
- How much the added Dev output, practice comparisons and live budget feedback contributed to the round 5 improvement remains uncertain.
- E010’s sealed Test performance is still unknown.
