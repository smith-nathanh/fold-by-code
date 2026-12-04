# E007: clean-slate multi-round autoresearch across all four garment categories

[E005](E005-a-library-across-starts.md), [E006 (Job 13)](E006-optimizing-the-inherited-library.md#paired-run-claude-fable-52-job-13), and [E006a](E006a-zero-shot-held-out-shorts.md) established that a coding agent (`claude-fable-5-2`, medium reasoning) can evolve a fast, standalone shorts folder (`python -m work.fold`), but only inside the single garment and narrow spatial region it practised on.

**E007** scales this to all four LeHome garment categories (`pant_short`, `pant_long`, `top_short`, `top_long`) and full-workspace random poses, starting from a **completely empty `work/`** (nothing carried forward from E005/E006). Each round lets the agent practice interactively across the Train pool (`splits/train.json`), then scores its committed `python -m work.fold` completely zero-shot (**\$0.00 LLM spend**, 600-step budget, unannounced garment category) on the 32-trial held-out Dev suite (`splits/dev.json`), promoting or reverting the champion library after every round.

| | |
|---|---|
| Status | First 4 rounds complete (`21/32` = **65.6%** zero-shot Dev champion, **\$24.28** total spend); stopped on 2 consecutive discards. **Will restart from Round 3 (`9271db1`)** after adding simulator deadlock recovery (`1a46fbe`). |
| Code | `e767bc4` (`foldkit`), `rho-agent` `4640915` |
| Researcher | `claude-fable-5-2` (medium reasoning), `agent-driven` mode |
| Verifier | Zero-shot `python -m work.fold` via `--eval-suite splits/dev.json` (**\$0.00 LLM**, 32 fixed trials, 600-step cap, unannounced category) |
| Starting state | Empty `work/` (from scratch) |
| Practice round | 32 episodes × 600 steps across all 20 Train garments via in-place `r.reset(category=...)`, max 3 `same_start=True` retries, \$15/round cap (\$13 actor + \$2 reserved consolidator) |
| Stopping rule | Dev ≥ 80% overall (`26/32`) and ≥ 62.5% (`5/8`) per category, 2 consecutive discards, 10 rounds max, or \$50 total spend cap |

## Train / Dev / Test splits

All 48 public LeHome garments (`Seen_0..9` and `Unseen_0..1` across 4 categories) are frozen into three disjoint manifests in `splits/`:

| Split | File | Garments (per category → total) | Seeds | Role |
|---|---|---|---|---|
| **Train** | `splits/train.json` | `Seen_0..4` (5/cat → **20 garments**) | Round blocks in `100..899` | Interactive practice rounds (agent switches garments freely via `r.reset(category=...)`). |
| **Dev** | `splits/dev.json` | `Seen_5..6` (2/cat → **8 garments**) | Fixed `1000..1003` (4/garment → **32 trials**, 8/cat) | Zero-shot verifier (`python -m work.fold`, \$0 LLM) for KEEP/DISCARD selection and anonymized `DEV_REPORT.md` summaries. |
| **Test** | `splits/test.json` | `Seen_7..9` (12) + `Unseen_0..1` (8) = **20 garments** | Fixed `9000..9009` (10/garment → **200 trials**) | Sealed final evaluation — untouched during autoresearch. |

## Results (Rounds 0–4)

Run directory: `results/e007-fable-scratch/` (Jobs 17–24, 2026-12-03 UTC).

| Round | Jobs (Practice / Dev) | `work/` commit | Dev Overall | `pant_short` | `pant_long` | `top_short` | `top_long` | Median Steps | Unstable | Spend | Decision |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | — | *(empty)* | `0/32` (0.0%) | `0/8` | `0/8` | `0/8` | `0/8` | — | 0 | \$0.00 | `BASELINE` |
| 1 | Job 17 / Job 18 | `1e97165` | `20/32` (62.5%) | **`8/8`** | `0/8` | **`7/8`** | `5/8` | 299 | 0 | \$7.05 | **`KEEP`** |
| **2** | **Job 19 / Job 20** | **`46af1ca`** | **`21/32` (65.6%)** | **`8/8`** | `0/8` | `6/8` | **`7/8`** | **299** | 1 | \$6.71 | **`KEEP` (champion)** |
| 3 | Job 21 / Job 22 | `9271db1` | `19/32` (59.4%) | **`8/8`** | **`1/8`** | `5/8` | `5/8` | 299 | 0 | \$6.72 | `DISCARD` (`top_long` drop) |
| 4 | Job 23 / Job 24 | `96c5732` | `21/32` (65.6%) | **`8/8`** | `0/8` | **`7/8`** | `6/8` | 299 | 1 | \$3.80 | `DISCARD` (tied at 21) |
| **Total** | | | **Best: `21/32` (65.6%)** | **100%** | **0%** *(1/8 R3)* | **75–87.5%** | **87.5%** | **89 / 299** | — | **\$24.28** | Stopped (2 discards) |

## Round-by-round observations

- **Round 1 (`1e97165`, `20/32`, \$7.05, KEEP):** Starting from an empty `work/`, the agent surveyed all four categories in the first 8 episodes, captured 19 depth fixtures, built a depth-only garment classifier, and solved three of four categories autonomously on unseen Dev meshes: **`pant_short` 8/8 in 89 steps**, **`top_short` 7/8 in 299 steps**, and **`top_long` 5/8 in 299 steps** (`20/24` = 83.3% across those three categories). `pant_long` remained `0/8`.
- **Round 2 (`46af1ca`, `21/32`, \$6.71, KEEP):** Fixed an exact-float comparison bug in grasp planning that had been rejecting valid plans, lifting `top_long` to **`7/8`** (`pant_short` `8/8`, `top_short` `6/8` — `21/24` = **87.5%** across the three solved categories). Replaced the `pant_long` pipeline with a legs-first-then-half-fold sequence (~448–518 steps), which folded 3 Train trousers (including clean full-retract folds on `Pant_Long_Seen_0` and `Pant_Long_Seen_2`) but scored `0/8` on Dev with 1 `simulator_unstable`.
- **Round 3 (`9271db1`, `19/32`, \$6.72, DISCARD):** Replaced the slow 518-step `pant_long` path with a faster, cleaner **two-step pipeline** (both arms fold the far leg onto the near leg, then the right arm folds ankles to waistband in `299–347` steps, `0` instability). This produced the **first held-out Dev `pant_long` fold** (`Pant_Long_Seen_6 seed=1002`, 299 steps) and passed **6/7 fold checks** on two additional Dev trials (`Pant_Long_Seen_5 seed=1002` and `Pant_Long_Seen_6 seed=1003`, missing only the last check at `1.18` vs `1.0`) plus **5/7** on three more. However, Isaac Sim deadlocked inside `env.switch_garment()` after episode 23, costing the agent its last 8 episodes before it could iterate on the single-arm lag in the second fold.
- **Round 4 (`96c5732`, `21/32`, \$3.80, DISCARD):** Because Round 3 was discarded, Round 4 started from Round 2's slower 518-step `pant_long` code, spent ~20 minutes re-exploring an earlier dead end, folded `Pant_Long_Seen_0` 3/3 on Train, but still scored `0/8` on Dev (`pant_short` `8/8`, `top_short` `7/8`, `top_long` `6/8`). Tying at `21/32` triggered the 2-consecutive-discard stop.

## Post-run diagnosis

1. **Classification was 32/32 (100%) on Dev across Rounds 2, 3, and 4.** No Dev failure in Rounds 2–4 was a misclassification.
2. **Round 3's `top_long` drop (`7/8 → 5/8`) was PhysX cloth variance, not a code regression:** Diffing Round 2 (`46af1ca`) vs. Round 3 (`9271db1`) confirmed that Round 3 did not modify any `pant_short`, `top_short`, or `top_long` folding code (`skills.py` only added an optional parameter used by `pant_long`). The same borderline Dev trials (`Top_Long_Seen_5 s=1002`, `Top_Long_Seen_6 s=1001`, `Top_Short_Seen_5 s=1003`) flipped pass/fail across Rounds 2, 3, and 4 with identical tops code. That ±1–2 trial variance on an 8-trial category tripped the strict `--max-category-drop 1` guard and discarded Round 3's genuine `pant_long` progress.
3. **Job 21 simulator deadlock (`1` out of `106` switches across E007):** `sim.log` stopped immediately after `[GarmentEnv] Old garment object deleted` during the 17th in-place garment switch. Because Isaac froze alive instead of exiting, `/sim_exited` never fired and subsequent agent resets burned episode slots.

## Next step: restart from Round 3

- Implemented the simulator stall watchdog and seamless restart recovery (`foldkit/sim_supervisor.py`, commit `1a46fbe`, 38/38 unit tests passing) so any switch deadlock (>120s without frame 0) kills the hung Isaac process group and replays that exact episode on a fresh simulator without burning an episode slot.
- **We will restart from Round 3's `work/` (`9271db1`)** — keeping the identical tops/shorts code (`8/8` shorts, `6–7/8` short tops, `6–7/8` long tops) while building directly on Round 3's 299-step `pant_long` architecture — capped at **5 rounds maximum and \$25 total spend**, with `--max-category-drop 2` and `--plateau-rounds 3` so ±2-trial cloth variance on 8 Dev trials does not discard real `pant_long` gains.
