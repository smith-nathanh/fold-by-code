# E013 — Can varied practice improve E011 on unfamiliar garments?

**E013 folded 131/200 Test starts (65.5%), down from [E011 round 2](E011-codex-local.md#test-results) at 137/200 (68.5%).** E013 corrected 13 short-sleeved shirt classification errors but completed only one of those folds. The largest decline came on long trousers, down six folds.

## Experiment design

[E012](E012-train-variation.md) started from scratch with shape variation and developed a different folding strategy. E013 asked what would happen if we kept E011's strongest controller as the starting point and gave the coding agent one more round of varied practice.

The agent inherited E011's code, Git history, 96 Train recordings and latest Dev report, including images of the two misses. It had access to the same 500 demonstrations. E011's Test results motivated the experiment, but the agent received no Test scores, recordings or failure descriptions.

Local Codex ran `gpt-6.3-astra` at medium effort. The agent had 142 minutes, 48 episodes and up to three attempts per placement. With [`--train-variation shape`](../notes/train-variation.md) enabled, fresh starts varied overall size and four garment dimensions independently within ±5%. Position, rotation and material could also change. Dev and Test used the original garments, one attempt per start and the same 600-action limit as Train.

## Frozen policy results

| Category | E011 Dev | E013 Dev | E011 Test | E013 Test | Change in Test folds |
|---|---:|---:|---:|---:|---:|
| Shorts | 8/8 | 8/8 | 45/50 | 43/50 | −2 |
| Long trousers | 8/8 | 8/8 | 28/50 | 22/50 | −6 |
| Short-sleeved tops | 6/8 | 5/8 | 16/50 | 18/50 | +2 |
| Long-sleeved tops | 8/8 | 8/8 | 48/50 | 48/50 | 0 |
| **Overall** | **30/32** | **29/32** | **137/200** | **131/200** | **−6** |

**[Dev](../splits/dev.json).** Both controllers identified all 32 starts correctly. E013 missed the same two short-sleeved starts as E011 and lost one more. In all three misses, the sleeve ends were close enough at an earlier check but too far apart at step 599. That was the only failed check on two starts.

**[Test](../splits/test.json).** Both policies folded 117 starts. E013 alone folded 14, E011 alone folded 20, and both missed 49. Across 20 garments with ten starts each, five improved, seven regressed and eight tied. E013 lost three folds on the held-back Seen garments (83 to 80 of 120) and three on the public Unseen garments (54 to 51 of 80).

All 69 E013 misses reached the step limit. E011 had 49 step-limit misses and 14 simulator instabilities. Neither policy had a module error. Both took a median of 359 steps on successful folds.

## Where the six folds went

Each controller printed its category prediction before moving. Matching those predictions and outcomes by garment and seed separates the starts where recognition changed from those where the controllers agreed.

| Correct category on Test | Starts | E011 folds | E013 folds | Change |
|---|---:|---:|---:|---:|
| Both policies | 169 | 134 | 130 | −4 |
| E013 only | 13 | 0 | 1 | +1 |
| E011 only | 9 | 3 | 0 | −3 |
| Neither policy | 9 | 0 | 0 | 0 |

**Short sleeves.** Recognition errors fell from 21 to 8. On two shirts that E011 mistook for shorts on every start, E013 picked the right routine 12 times out of 20. It still failed to fold either shirt on any start.

**Long trousers.** Recognition errors rose from 1 to 10. E013 mistook one pair of long trousers for shorts on all ten starts. E011 had folded that garment three times. The other four pairs accounted for the remaining net loss of three trouser folds.

On the 169 starts both policies classified correctly, E013 gained 13 folds and lost 17. That accounts for four of the six lost folds overall.

## What the agent tried

All 48 physical attempts used shape variation. The agent tried 36 distinct placements across 17 of 20 [Train garments](../splits/train.json) and 13 of 14 base meshes. Recorded proportion changes ranged from −4.83% to +4.99%, extra rotation ranged from −4.42° to +4.84°, and 23 placements used a different material.

Across revisions the agent folded 29/36 fresh starts and 6/12 repeats. It used all its episodes in 75 minutes 59 seconds. The final revision ran on only four fresh starts, one per category, and folded all four.

- **Shirt grasps.** In episode 1 both grippers lifted a tall short-sleeved shirt and then lost the hem. The agent moved the pickup 15 mm farther up the shirt and changed the carry motion. On the same placement in episode 4 it finished the fold in 389 steps.
- **Shirt edges.** In episode 23 the controller mistook a short-sleeved shirt for shorts. To limit the effect of stray points, the agent measured the front-to-back span along each side of the garment between the 4th and 96th percentiles. The same placement folded in 359 steps on replay.
- **Trouser proportions.** In episode 37 a rotated pair of long trousers looked short in the camera's bounding box. The agent combined that measurement with an estimate from the garment's corners. The next replay identified the trousers correctly and still ran out of steps. The agent kept the recognition change and reverted an unsuccessful change to the carry motion.

## What the offline check predicted

Before Test, we compared the frozen classifiers on 68 E012 Train placements absent from both policies' practice records. E011 recognized 67/68 and E013 recognized 68/68. We then applied 96 [synthetic transformations](../foldkit/variants.py) to each recorded depth cloud, using 32 draws each from seeds 0, 13 and 42. Errors fell from 85 to 21 across 6,528 views, including a drop from 46 to zero on short sleeves.

Those views shared the same 68 starting observations. One placement accounted for 41 of the 46 short-sleeve errors. Counting each placement once, E013 made fewer errors on seven, more on five and the same number on 56. The check measured recognition on familiar garment designs and included no physical grasps or folds.

**E011 remains the stronger policy on this benchmark.** E013 had 144 cumulative practice slots versus E011's 96. The extra practice, changed training inputs and controller revisions occurred together. This comparison cannot isolate the effect of shape variation. An equal-budget comparison could start two continuations from the same E011 snapshot and vary only whether Train uses shape variation.

## Run record

- **December 19, 2026.** SkyPilot Train job 19 started from E011 snapshot `e6651f0`. Dev job 20 scored E013 snapshot `3b50bca` with controller `c459e08`. The harness was `d734250`.
- **December 20, 2026.** Test job 21 used the same frozen snapshot. All 277 input files matched Dev. The simulator restarted after 60 completed starts when the next garment failed to initialize. It then completed the remaining 140. All 200 initial poses matched E011 Test job 8. The cloth could still settle differently.

Local records are under `results/e013-e011-shape/`. The inherited Dev score is round 0. See `round-01-train.json`, `round-01-summary.json`, `current/STATE.md` and `recognition-check.csv`. With both Test runs present, run `.venv/bin/python results/e013-e011-shape/round-01-test/compare.py` from the repository root to verify the inputs and rebuild `round-01-test/paired.csv`. Test records stay outside the agent's round history.
