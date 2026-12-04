# E007a: continuing E007 from Round 3 with deadlock watchdog

[E007](E007-autoresearch-all-garments.md) reached `21/32` (**65.6%**) zero-shot on Dev from an empty `work/`, but discarded its Round 3 (`9271db1`) two-step `pant_long` breakthrough (`1/8` Dev fold in 299 steps, `0` instability, `6/7` checks on two more trials) after an Isaac `switch_garment()` deadlock cost 8 practice episodes and ±2-trial PhysX variance on untouched tops tripped `--max-category-drop 1`.

**E007a** resumes directly from E007 Round 3's `work/` (`9271db1`, Dev baseline `19/32`), adding the simulator stall watchdog (`1a46fbe`, `foldkit/sim_supervisor.py`) and relaxing the variance guards to `--max-category-drop 2` and `--plateau-rounds 3`, bounded to **5 rounds / \$25 total spend**.

| | |
|---|---|
| Status | Complete — **22/32 (68.75%)** best zero-shot Dev score on Round 3 (**\$21.68** total spend across 5 rounds); stopped on the 5-round cap. |
| Code | `1a46fbe` (`foldkit` + simulator watchdog), `rho-agent` `4640915` |
| Researcher | `claude-fable-5-2` (medium reasoning), `agent-driven` mode |
| Verifier | Zero-shot `python -m work.fold` via `--eval-suite splits/dev.json` (**\$0.00 LLM**, 32 fixed trials, 600-step cap, unannounced category) |
| Starting state | E007 Round 3 `work/` (`9271db1`, Job 22 Dev baseline `19/32`: `8/8`, `1/8`, `5/8`, `5/8`) |
| Practice round | 32 episodes × 600 steps across all 20 Train garments (`splits/train.json`), max 3 `same_start=True` retries, \$15/round cap |
| Stopping rule | Dev ≥ 80% overall (`26/32`) and ≥ 62.5% (`5/8`) per category, 3 consecutive discards, 5 rounds max, or \$25 total spend cap |

## Results (Rounds 0–5)

Run directory: `results/e007a-fable-from-r3/` (Jobs 25–34, 2026-12-04 UTC).

| Round | Jobs (Practice / Dev) | `work/` commit | Dev Overall | `pant_short` | `pant_long` | `top_short` | `top_long` | Median Steps | Unstable | Spend | Decision |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | *(E007 R3 seed)* | `9271db1` | `19/32` (59.4%) | **`8/8`** | `1/8` | `5/8` | `5/8` | 299 | 0 | \$0.00 | `BASELINE` |
| 1 | Job 25 / Job 26 | `bacf8a6` | `20/32` (62.5%) | **`8/8`** | `0/8` | `6/8` | `6/8` | 299 | 0 | \$5.04 | **`KEEP`** (+1) |
| 2 | Job 27 / Job 28 | `37c19b1` | `20/32` (62.5%) | **`8/8`** | `0/8` | **`8/8`** | `4/8` | 299 | 0 | \$4.74 | `DISCARD` (tied at 20) |
| **3** | **Job 29 / Job 30** | **`257564d`** | **`22/32` (68.8%)** | **`8/8`** | **`1/8`** | **`7/8`** | **`6/8`** | **299** | **0** | **\$6.35** | **`KEEP` (champion)** |
| 4 | Job 31 / Job 32 | `689e989` | `22/32` (68.8%) | **`8/8`** | **`1/8`** | `6/8` | **`7/8`** | 299 | 0 | \$3.08 | `DISCARD` (tied at 22) |
| 5 | Job 33 / Job 34 | `0a1d2c1` | `19/32` (59.4%) | **`8/8`** | `0/8` | `6/8` | `5/8` | 299 | 0 | \$2.47 | `DISCARD` (`19 < 22`) |
| **Total** | | | **Best: `22/32` (68.8%)** | **100% (40/40)** | **0–12.5%** | **75–100%** | **50–87.5%** | **89 / 299** | **0** | **\$21.68** | Stopped (5-round cap) |

### Per-garment breakdown (Round 3 champion `257564d`, Job 30)

| Category | Garment | Folded | Median Steps | Notes |
|---|---|---:|---:|---|
| `pant_short` | `Pant_Short_Seen_5` | **4/4** | 89 | 100% across all 5 rounds |
| `pant_short` | `Pant_Short_Seen_6` | **4/4** | 89 | 100% across all 5 rounds |
| `pant_long` | `Pant_Long_Seen_5` | **0/4** | — | 3/4 routed to `side grip` (length 0.351–0.372 m); 1/4 `end grip` left extent `0.228 / 0.361` |
| `pant_long` | `Pant_Long_Seen_6` | **1/4** | 299 | 4/4 routed to `side grip` (length 0.319–0.325 m); `seed=1002` folded |
| `top_short` | `Top_Short_Seen_5` | **4/4** | 299 | Untouched since E007 R2 |
| `top_short` | `Top_Short_Seen_6` | **3/4** | 299 | Miss (`seed=1002`) logged `hem target short by 0.06 right` |
| `top_long` | `Top_Long_Seen_5` | **3/4** | 299 | Untouched since E007 R2 |
| `top_long` | `Top_Long_Seen_6` | **3/4** | 299 | Untouched since E007 R2 |

## Round-by-round observations

- **Round 1 (`bacf8a6`, `20/32`, \$5.04, KEEP):** Modified only `pant_long`. Introduced an **end grip** (sliding a finger under both cuffs along the strip with open+rise release) for narrow-leg trousers and kept the **side grip** for wide/short ones, gated by `ankle_gap < 0.02 or length < 0.37 m`. Reached `6/7` on Train narrow-leg garments (`g0/g1/g2`), but dropped to `0/8` on Dev because the `length < 0.37 m` cutoff sent 7/8 Dev trials to `side grip`. Promoted to `20/32` solely because untouched tops fluctuated `10/16 → 12/16`.
- **Round 2 (`37c19b1`, `20/32`, \$4.74, DISCARD):** Modified only `pant_long` (pull-apart half fold, waist-edge grip `LEN_IN=-0.03`, lower-cuff lateral hint). Scored `2/5` on final Train runs and `0/8` on Dev; untouched tops swung to `8/8` `top_short` and `4/8` `top_long`, tying at `20/32`.
- **Round 3 (`257564d`, `22/32`, \$6.35, KEEP — champion):** Modified only `pant_long`. Added a **strip drag toward the right arm** (`LEN_DRAG` up to 15 cm) before the length fold-over so the gripper no longer lay flat at full reach, plus `HF_SHORT=-0.02` so the upper cuff lay proud past the lower cuff. Achieved `4/8` on Train narrow-leg garments and `1/8` on Dev (`Pant_Long_Seen_6 seed=1002`, 299 steps), while untouched tops scored `13/16` (`7/8` `top_short`, `6/8` `top_long`) for the `22/32` high.
- **Round 4 (`689e989`, `22/32`, \$3.08, DISCARD):** Modified only `pant_long` (closed-loop landing correction before cuff release, re-fold pass when >180 steps remain). Kept `1/8` on Dev `pant_long` and tied `22/32` (`6/8` `top_short`, `7/8` `top_long`).
- **Round 5 (`0a1d2c1`, `19/32`, \$2.47, DISCARD):** Modified only `pant_long`. Removed the `length < 0.37 m` cutoff so **all 8 Dev `pant_long` trials** used `end grip + drag`, and added post-drag waistband re-measurement (`HF_SHORT=+0.02`, `LEN_IN=0`). Scored `5/6` on Train narrow-leg trousers, but **`0/8` on Dev**, where every trial showed the waistband moving far less than expected during the drag (e.g., `drag strip by 0.073`, `waist end after drag -0.134 expected -0.068`, final `extent 0.22–0.33 of 0.36`).

## Post-run diagnosis

1. **Zero simulator instability across 160 Dev trials and 5 full practice rounds:** The `sim_supervisor` watchdog eliminated the Job 21 switch deadlock completely (`0` unstable episodes in all 5 Dev evaluations).
2. **All 5 rounds touched only `pant_long`; Dev gains were mostly tops variance:** Across Rounds 0–5, untouched tops (`top_short + top_long`, 16 trials) scored **`10/16 → 12/16 → 12/16 → 13/16 → 13/16 → 11/16`** purely from PhysX cloth noise, while `pant_short` held **`8/8`** in every single round (`40/40`). Single-point `dev_folded > best` promotion therefore let lucky tops rolls promote Round 1 (`pant_long` `1/8 → 0/8`) and drove most of the `19 → 22` swing.
3. **Train-to-Dev generalization gap on `pant_long`:**
   - Rounds 1–4 overfit the grip-selection threshold (`length < 0.37 m`) to the 5 Train trousers (only ~5 mm margin between `g4` at `0.347–0.361 m` and `g0/g1/g2` at `≥ 0.375 m`), unintentionally routing 7/8 shorter Dev trousers (`0.319–0.372 m`) away from the `end grip + drag` code path.
   - When Round 5 finally routed all 8 Dev trousers through `end grip + drag`, the drag slipped or carried only one leg on the shorter Dev meshes, leaving half-folded extents (`0.19–0.33` of `0.32–0.37`).
4. **Harness gaps motivated `harness-v2` (`b28d1a4`):**
   - **Untested final-commit constant flip:** Round 3's champion `README.md` (`results/e007a-fable-from-r3/champion/README.md`) documents that the agent flipped `HF_SHORT` back to `-0.02` in its final commit after running its last entrypoint checks on `+0.02`, so `HEAD` was never executed as-is on the simulator. `foldkit/work_guard.py` now enforces that shipped control code matches a snapshot verified on `/actor/submit`.
   - **Thin cross-round memory:** `failed-lessons.md` truncated discarded summaries to 300 characters; `work/STATE.md` now provides an unbounded cross-round lab notebook.
   - **Disk/video inspection:** `foldkit/video.py` now encodes every-2-step H.264 MP4s on-VM and deletes raw PNG frames.
