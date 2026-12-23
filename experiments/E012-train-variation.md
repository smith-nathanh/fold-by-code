# E012 — Does varying garment shape during practice improve generalization?

**Round 2 complete.** On December 17, 2026, E012 folded **25/32 (78.1%) on Dev**, up from 23/32 in round 1. Both additional folds came from short-sleeved tops. [E011](E011-codex-local.md#dev-results) folded 30/32 after two rounds. E012 has not run on Test.

## Goal

Test whether a coding agent that practices on garments with varying proportions builds a policy that recognizes and folds more unfamiliar garments. The main measure is successful folds on the same 200 held-out [Test starts](../splits/test.json) used for E011.

## Round 1 results

Both frozen policies had one attempt on each of the same 32 Dev starts. Medians include successful folds only.

| Category | E011 round 1 | E012 round 1 | E012 median steps |
|---|---:|---:|---:|
| Shorts | 8/8 | 8/8 | 119 |
| Long trousers | 8/8 | 5/8 | 419 |
| Short-sleeved tops | 6/8 | 3/8 | 599 |
| Long-sleeved tops | 6/8 | 7/8 | 419 |
| **Overall** | **28/32** | **23/32** | **419** |

E012 identified the correct garment category on all 32 starts. All nine misses reached the 600-action limit. There were no simulator instabilities or execution errors on Dev. Short-sleeved tops were the hardest category. Even the three successful folds took a median of 599 steps.

Matching by garment and seed, both policies folded 20 starts, E011 alone folded eight, E012 alone folded three and both missed one. Whether E012 improves recognition or folding on Test remains open.

## Round 2 results

Round 2 inherited round 1's verified snapshot `ca22745`, Train recordings, Dev report and images of the nine misses. The verifier scored the new policy on the same 32 starts. Medians include successful folds only.

| Category | Round 1 folds | Round 2 folds | Round 1 median steps | Round 2 median steps |
|---|---:|---:|---:|---:|
| Shorts | 8/8 | 8/8 | 119 | 119 |
| Long trousers | 5/8 | 5/8 | 419 | 449 |
| Short-sleeved tops | 3/8 | 5/8 | 599 | 449 |
| Long-sleeved tops | 7/8 | 7/8 | 419 | 539 |
| **Overall** | **23/32** | **25/32** | **419** | **419** |

**Short sleeves improved on the first pass.** The agent found that the lowest point on a sleeve outline could be the armpit. It changed the gripper to approach from the side at the height of the outer tip. At step 299, the sleeve ends were close enough on 8/8 starts, up from 0/8. Sleeve retries fell from eight to zero. Each of the three remaining short-sleeved misses failed only one check at the end, with a hem corner too far from its shoulder.

Across all categories, round 2 fixed four misses and lost two previous successes. Long trousers and long-sleeved tops each gained one start and lost one. All 32 category predictions were correct. The seven misses reached 600 actions, with no simulator instabilities or execution errors.

## Why run this experiment?

The 20 Train garments use only 14 distinct meshes. Five short-sleeved tops share two shapes. [E011 round 2](E011-codex-local.md#test-results) folded 30/32 on Dev and 137/200 on Test. It identified every Dev garment correctly, yet mistook 21 of 50 short-sleeved Test starts for shorts. Recognition alone would leave another problem. On 21 of the 49 long-trouser starts it identified correctly, the controller ran out of steps.

Our hypothesis is that changing proportions during practice will expose both kinds of failure while the agent still has time to revise its policy.

## What changes

Round 1 started with an empty `work/` and `--train-variation shape` enabled. Fresh Train starts vary the simulated cloth itself, including sleeve, torso, waist and leg dimensions. Size, pose and appearance can also change. The agent can request original garments, replay a variation and test recognition offline on recorded depth data with entire mesh families held out. The agent chooses its experiments and folding strategy.

E012 kept E011's model and per-round budget. Local Codex ran `gpt-6.3-astra` at medium reasoning effort with 142 minutes, 48 practice episodes, up to three attempts per start and 600 actions per episode. It used the same [Train pool](../splits/train.json) and 500 original demonstrations. The [Train variation notes](../notes/train-variation.md#e012-launch-preview) include the launch preview and simulator checks.

After round 2, a [local shape coverage check](../notes/train-variation.md#e012-shape-coverage) found that six of eight short-sleeved Dev starts in each round appeared narrower relative to their length than all 17 distinct short-sleeved Train placements. The check compared wider variation ranges offline. Both completed rounds used the original ±5% setting.

## Round 1 run record

The first launch (job 14) used an older Codex CLI that could not run the requested model. It consumed one practice slot and five seconds without taking a robot action. Job 15 resumed the same round with the bundled CLI and the remaining 47 slots. The agent took robot actions in 40 episodes and used seven for observation only. It exhausted the episode budget after 67 minutes and 15 seconds of counted practice time.

The harness ran at `d734250`. Dev job 16 evaluated the frozen policy saved in snapshot `ca22745`. All 24 files in the verifier's checksum manifest matched the local snapshot. The run directory is `results/e012-train-variation/`. The round 1 Dev results are in `round-01-summary.json`.

## Round 2 run record

Train job 17 used the same harness, model and budgets. The agent used all 48 slots in 70 minutes and 35 seconds of counted practice time. It used one slot for observation and made 47 physical attempts across all 20 Train garments. Across revisions it folded 33 of 40 placements on the first attempt and succeeded on three of seven retries.

Dev job 18 evaluated snapshot `d8ef148` with controller `2e76485`. All 26 files in the verifier's checksum manifest matched the local snapshot. The run directory contains the latest policy in `current/` and the Dev results in `round-02-summary.json`.

## How to judge the result

- Compare each frozen policy on the unchanged 32 [Dev starts](../splits/dev.json) against the corresponding E011 round. E011 folded 28/32 in round 1 and 30/32 in round 2.
- Freeze the final policy before Test. Compare one 600-action attempt per start against E011's 137/200, reporting gains and losses on matching garment and seed pairs. E011's Test score came after two rounds. Report any difference in training budget.
- Break down failures by category, including recognition errors where observable, step limits and simulator instability. Count unstable attempts as misses. Keep Test feedback outside the coding agent's practice loop.

A higher Dev score alone would leave the question open. A Test improvement would support the combined training setup. Independent coding sessions, other variations and simulator recovery also changed, so one comparison cannot isolate the effect of shape alone.
