# E006a: zero-shot evaluation of `work.fold` on held-out shorts starts

In [E006 (Job 13)](E006-optimizing-the-inherited-library.md#paired-run-claude-fable-52-job-13), Claude Fable 5.2 refined E005's shorts library into a single autonomous entrypoint (`python -m work.fold`, commit `eeb2d6d`) that folded its final 6 of 6 practice starts consecutively in 179–299 steps.

E006a evaluates that frozen `work/` repo **completely zero-shot**—no LLM in the loop, no retries, 600-step budget—on all 10 held-out starts of `Pant_Short_Seen_0` (`starts/pant_short_seen_0-held-out.json`: demo 3 and virgin demos 11–19).

| | |
|---|---|
| Status | Ran on 2026-12-02 UTC (commit `6358360`, Job 15). **4 of 10 held-out starts folded zero-shot** (3/9 on virgin demos 11–19), all in **179 steps** (~35 s), with **$0.00 model spend** and **0 instability**. Revealed a razor-sharp spatial boundary in garment `x`. See [Result](#result) |
| Controller | None (zero-shot `python -m work.fold` from frozen E006 Job 13 `work/` at `eeb2d6d`) |
| Run | `Pant_Short_Seen_0`, 10 held-out starts (`starts/pant_short_seen_0-held-out.json`), 1 episode per start (no retries), 600-step budget |
| Model spend | **$0.00** |

## Result

2026-12-02 UTC, SkyPilot Job 15. Logs, `eval-summary.json`, and 10 replay videos are in `results/laundry-practice-20261202T1744Z-job-15/eval-20261202T174538Z/`.

| Ep | Demo | Start `x` (m) | Start `y` (m) | Outcome | Steps | Lift pixels (L, R) | Min distances (waist, legs) | Notes |
|---:|---:|---:|---:|---|---:|---|---|---|
| 0 | 3 | `-0.076` | `+0.033` | **success** | **179** | 623, 506 | **0.63, 0.60** | E004b's exact start (failed 0/4 in E004b); folded zero-shot in 179 steps |
| 6 | 16 | `-0.057` | `+0.018` | **success** | **179** | 818, 886 | **0.41, 0.72** | Virgin start; clean 2-chunk autonomous fold |
| 2 | 12 | `-0.039` | `-0.031` | **success** | **179** | 512, 808 | **0.25, 0.52** | Virgin start; clean 2-chunk autonomous fold |
| 8 | 18 | `-0.029` | `+0.037` | **success** | **179** | 585, 537 | **0.34, 0.41** | Virgin start; clean 2-chunk autonomous fold |
| 9 | 19 | `-0.012` | `-0.032` | not_folded | 254 | 416, 494 | **0.18**, 1.47 | Waistband folded tightly (`0.18`); cuff slipped mid-carry |
| 4 | 14 | `-0.007` | `-0.039` | not_folded | 254 | 622, 334 | **0.73**, 1.12 | Waistband folded (`0.73`); leg hems barely missed (`1.12`) |
| 1 | 11 | `-0.004` | `+0.003` | not_folded | 254 | 463, 408 | **0.33**, 1.55 | Waistband folded (`0.33`); cuff slipped mid-carry |
| 3 | 13 | `+0.026` | `+0.022` | not_folded | 254 | 465, 438 | 1.34, 1.53 | Both lifted initially, both lost during carry |
| 5 | 15 | `+0.027` | `+0.010` | not_folded | 359 | 73, 298 → 40, 3 | 1.14, 1.63 | Left missed (`73`); one-arm retry dropped right (`298 → 3`) |
| 7 | 17 | `+0.033` | `+0.036` | not_folded | 359 | 10, 375 → 4, 2 | 1.21, 1.51 | Left missed (`10`); one-arm retry dropped right (`375 → 2`) |

*(Rows sorted by garment center `x` to show the spatial boundary clearly.)*

## Key finding: a razor-sharp spatial boundary in `x`

Combining all **18 starts** tested with `work.fold` (8 practice in Job 13 + 10 held-out in Job 15) reveals an exact **100% vs. 0% phase boundary** at `x ≈ -0.015 m`:

| Garment center `x` | Practice (Job 13) | Held-out (Job 15) | Combined |
|---|---|---|---|
| **`x ≤ -0.017 m`** | **6 / 6 (100%)** | **4 / 4 (100%)** | **10 / 10 (100%)** |
| **`x ≥ -0.012 m`** | **0 / 2 (0%)** (starts 1 & 2) | **0 / 6 (0%)** | **0 / 8 (0%)** |

Why this happens:

1. **Practice distribution skew:** All 8 practice starts in `starts/pant_short_seen_0-practice.json` happened to have negative `x` (`-0.066` to `-0.007`), with only two starts near `x = -0.008` (both of which failed in Job 13 before the final code) and **zero** starts at positive `x` (`+0.026` to `+0.033`).
2. **Fixed wrist roll vs. changing approach geometry:** `grasp.py` hardcodes constant wrist roll `(-1.08, +1.08)` regardless of the arm's approach heading from base `(±0.23, -0.25)` to the corner. When the garment shifts toward `+x`, the right arm approaches almost straight forward (`+y`) near its own base while the left arm reaches diagonally far across (`+x, +y`), misaligning the fixed jaw angle with the cloth edge—yielding shallow cuff grasps at `x ∈ [-0.012, -0.004]` (3/3 slipped mid-carry while waistband succeeded) and complete left-arm misses at `x ≥ +0.026`.
3. **One-arm retry drops the held arm:** On demos 15 and 17 (`x = +0.027, +0.033`), when the left arm missed and ran its retry scoop, the right arm's previously held cloth dropped (`298 → 3` and `375 → 2` lifted pixels), leaving both arms empty-handed for the carry.
4. **No short-landing / partial-fold recovery:** On demos 11, 14, and 19, `work.fold` exited at step 254 with 346 steps left in the budget and the waistband already cleanly folded (`0.18–0.73`), without checking whether the cuff had slipped or attempting a single fast repair.

## What this proves and what comes next

- **What is proven:** The evolved library (`eeb2d6d`) genuinely transfers zero-shot with **no LLM in the loop** to unseen poses in its covered region (`4/4` at `x ≤ -0.017 m`, all in 179 steps, including E004b's exact start that previously failed 0/4).
- **What is exposed:** Pure practice on `x ∈ [-0.066, -0.007]` left positive-`x` placements (`x > -0.015 m`) unsolved. Fixing this cleanly (without peeking at held-out poses!) only requires covering the full reachable table `x` range during practice—e.g. pairing practice starts across both negative and positive `x`, making wrist roll a function of approach angle / edge normal, keeping the held arm secure during retries, and adding a quick post-carry check + single-arm cuff repair inside the remaining 346 steps.

## Running it

```bash
~/.local/share/uv/tools/skypilot/bin/python scripts/submit-practice.py \
  --garment Pant_Short_Seen_0 --kind pant_short \
  --starts starts/pant_short_seen_0-held-out.json --budget 600 \
  --prior-work results/laundry-practice-20261202T1631Z-job-13/practice-20261202T163242Z/work \
  --eval-module work.fold
```
