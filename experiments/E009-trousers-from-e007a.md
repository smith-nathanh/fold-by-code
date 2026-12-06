# E009: long trousers from the E007a library, and what the scorer really tests

[E007a](E007a-fable-from-r3.md) ended at `22/32` on Dev with `pant_long` stuck at `0–1/8` through five rounds. **E009** gave the same library two more rounds on long trousers only, with three new practice aids: the scorer's per-condition readings (`obs["fold_checks"]`), the organizers' trouser demonstrations, and `r.trial(...)`.

Trousers did not improve. The useful result is the diagnosis that followed: our simulator graded long trousers on seven conditions where the competition uses four, the agent never knew what any condition measured, and he never saw how his folds failed on Dev.

| | |
|---|---|
| Status | Complete. Two rounds, `pant_long` `0/8` then `1/8` on Dev, **\$8.22** total. Stopped by decision after round 2. |
| Code | `85ed654` (simplified `scripts/autoresearch.py`, practice feedback) |
| Researcher | `claude-fable-5-2` (medium reasoning), `rho-agent` |
| Verifier | Zero-shot `python -m work.fold` on `splits/dev.json` (32 trials, 600-step cap, no model cost) |
| Starting state | E007a round 3 `work/` (`257564d`, Dev `22/32`) |
| Practice round | 32 episodes × 600 steps, `--only pant_long`, 25 trouser demonstrations (5 per practice garment), \$15/round cap |
| Operator notes | `results/e009-note.md` (round 1), `results/e009-note-round2.md` (round 2), passed with `--note` |

## Results

Run directory: `results/e009-trousers/` (Jobs 41–44, 2026-12-05 UTC).

| Round | Jobs (Practice / Dev) | `work/` commit | Dev overall | `pant_short` | `pant_long` | `top_short` | `top_long` | Unstable | Spend |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | *(E007a round 3)* | `257564d` | `22/32` | `8/8` | `1/8` | `7/8` | `6/8` | 0 | \$0.00 |
| 1 | Job 41 / Job 42 | `1ba23e8` | `21/32` | `8/8` | `0/8` | `8/8` | `5/8` | 0 | \$2.46 |
| 2 | Job 43 / Job 44 | `8873150` | `18/32` | `8/8` | `1/8` | `6/8` | `3/8` | 1 | \$5.76 |

- **Round 1** replaced the trouser length fold with the demonstrations' approach: after the half fold (far leg laid on the near leg), the right arm slides under both cuffs from the open end, carries them to the waistband, and holds across a scoring step. About 40% on four of the five practice garments, `0/5` on the wide-leg one. He stopped after 39 minutes with 3 starts unused, believing his model budget was nearly spent (it was \$2.46 of \$15).
- **Round 2** changed one shipped constant (the jaw's final position, 7 cm inside the waistband end to 5.5 cm) and tried nine variants behind switches, 2 folds in 18 runs. The shipped setting was run twice. His notes: the usable jaw position is "a window of 2–3 cm", and "find out what c2/c3 are" is the first open question.
- **Tops fell from `13/16` to `9/16` in round 2 with no change to their code.** The round 2 diff touches only the trouser length fold and its constants. This is most likely the same run-to-run variation E007a saw (`10–13/16`), but `9/16` is below that range and it was not rerun.

## What went wrong, specifically

1. **The simulator graded trousers on seven conditions; the competition uses four.** The official checker (`success_checker_chanllege.py`, `check_pant_long`) has four conditions. The simulator fork we run (`garment_bi_v2.py`, `_update_check_status_cache`) appends three more, each requiring a left–right landmark pair to be within 20 cm × scale, and counts a fold only when all seven pass. Those three are what require the legs to lie on top of each other.
2. **Removing the extra three would not have rescued Dev.** Rescoring the logged readings of eight earlier Dev runs (Jobs 26, 28, 30, 32, 34, 38, 42, 44) under the official four moves trousers from `3/64` to `6/64`. Round 2's practice episodes move from `8/32` to `11/32`.
3. **The dominant Dev failure is the near-leg ankle not reaching the waistband.** Official condition 1 was missed in 5 of 8 trials in round 1 and 5 of 7 failures in round 2, with readings up to 2.44 (flat garment: about 3.3). The far-leg ankle passed in nearly all of them: the single-point pinch under both cuffs often carries only the top leg on the Dev garments. On practice garments this failure is rare.
4. **The second Dev failure is condition 3, "right knee stays its full distance from the right waistband end"** (5 of 7 in round 2, readings 0.69–0.85). On the first practice garment the knee sits about 18.5 cm from the waistband on flat cloth and the threshold is 12.6 cm, so a clean fold at the knee leaves it untouched; the misses come from the pinch dragging and bunching the thigh.
5. **He was working blind in three ways.** He did not know what any condition measured, he received Dev scores but no Dev readings, and he could not see his model spend.
6. **He does not correct a near miss.** The routine exits at step 300–365 of 600.

## Landmarks

Each garment has six landmark vertices (`check_point` in its `*_obj_exp.json`). Mapped from the meshes of three garments per category in `lehome/asset_challenge`:

| Category | `p0`, `p1` | `p2`, `p3` | `p4`, `p5` |
|---|---|---|---|
| `top_long`, `top_short` | shoulders | sleeve ends | bottom hem corners |
| `pant_short` | waistband ends | outer edges at hip height (not tested) | leg hems |
| `pant_long` | waistband ends | knees | ankle cuffs |

`p0`, `p2`, `p4` are on one side and `p1`, `p3`, `p5` on the other. The official long-trouser conditions are per leg: ankle to its own waistband end at most a threshold, knee to that waistband end at least a threshold. Nothing compares the two legs.

## Changes made as a result (`b62ce5b`, `9d19c89`)

- **Scoring:** the bridge counts a long-trouser fold on the official four conditions and ends the episode there (`official_conditions` in `foldkit/bridge.py`). Unit-tested; the case where the four pass and the extra three do not has not yet occurred on the simulator.
- **`TASK.md`:** the exact conditions for all four categories, the landmark locations, a plain-terms summary per category, and that readings are distance ÷ threshold. The "flat, compact rectangle" line is removed.
- **Dev report:** one table per category with a row for every failed trial, a column per condition, and a count of how often each condition was missed.
- **Demonstrations:** all 25 for each of the 20 practice garments (500), described as the organizers' scripted folds. A replay check of 11 (Jobs 45–48) folded 10.
- **`--note`:** operator message placed at the top of the agent's Dev report.

## Not resolved

- Whether the tops drop in round 2 was variation.
- Whether the official checker's scoring interval (every 50 steps) matters against ours (every 30).
- The agent still cannot see his model spend.
- Next: [E010](E010-fable-from-scratch.md) starts from an empty `work/` with all of the above.
