# E007: multi-round autoresearch across all four garment categories

[E005](E005-a-library-across-starts.md) and [E006 (Job 13)](E006-optimizing-the-inherited-library.md#paired-run-claude-fable-52-job-13) showed that a coding agent (`claude-fable-5-2`, medium reasoning) inheriting a Git-backed `work/` repository can diagnose physical root causes and evolve an autonomous, 179-step shorts folder (`python -m work.fold`). [E006a](E006a-zero-shot-held-out-shorts.md) evaluated that frozen library completely zero-shot ($0.00 LLM spend) on held-out starts and proved two things:

1. **Zero-shot generalization works inside the practised workspace:** 10/10 starts with `x ≤ -0.017 m` folded autonomously in 179–299 steps (6/6 practice + 4/4 held-out).
2. **Anything outside the practice distribution fails:** 0/8 starts with `x ≥ -0.012 m` folded because the 8 practice starts were skewed to negative `x`, and `work/` still only handles shorts (no garment classifier, no multi-step release, no long trousers or tops).

**E007** scales this into a Karpathy-style **multi-round autoresearch loop** across all four LeHome garment categories (`pant_short`, `pant_long`, `top_short`, `top_long`) and full-workspace random poses. Each round lets a coding agent inherit the current champion `work/` repo, practice interactively, and propose a candidate library; a **$0.00-LLM zero-shot Dev verifier** scores the candidate across all four categories and keeps or reverts it. Once Dev performance plateaus, the frozen champion is evaluated **once** on a strictly sealed **20-garment (200-trial) Test Set**—both **zero-shot code-only** and **code + test-time agent fallback**—paired head-to-head against Ilia Larchenko's released `lehome_sim` policy (`79.63%` competition reference).

Wait for Nathan's go-ahead before launching cloud jobs.

| | |
|---|---|
| Status | Harness, autoresearch code (items 1–5), and frozen `splits/{train,dev,test}.json` (all 48 public garments verified via `lehome/asset_challenge` on Hugging Face) complete and unit-tested (`29/29` tests passing). Ready for Round 0 Dev baseline + pilot rounds |
| Researcher | `claude-fable-5-2` (medium reasoning; optional paired `gpt-6.2-astra` branches), via `rho-agent` (`4640915`) |
| Verifier | Zero-shot `python -m work.fold` via `--eval-module` (**$0.00 LLM spend**, 600-step budget, 1 episode/trial, unannounced garment type) |
| Starting champion | **Empty `work/` (from scratch)** — clean-slate multi-garment experiment with no code carried forward from E005/E006 |
| Practice round | Agent-driven across all 4 categories in `splits/train.json` via in-place `r.reset(category=...)` (~5s swap), **32 episodes × 600 steps** (max 3 retries on `same_start=True`), \$15 emergency fuse (\$13 actor + \$2 reserved consolidator) |
| Target bar | Dev fold rate ≥80% overall (26/32) and ≥62.5% (5/8) in every category within 600 steps, or 2 consecutive non-improving rounds, max 4 rounds, or \$40 total cap |

## Train / Dev / Test split (strictly airtight)

LeHome's public asset release (`huggingface.co/datasets/lehome/asset_challenge`, under `objects/Challenge_Garment/Release/`) contains **48 garments** across 4 categories (12 per category: `Seen_0..9` that all competition entrants trained BC+RL on, plus `Unseen_0..1`; the remaining 32 competition unseen garments stayed private). All 48 asset names are verified and frozen into three disjoint manifests in `splits/`:

| Split | File | Garments (per category → total) | Random seeds | Who touches it? |
|---|---|---|---|---|
| **Train (Practice)** | `splits/train.json` | `Seen_0..4` (5/cat → **20 garments**) | Practice seeds (`100..999`) drawn from LeHome's full random pose distribution | Interactive Researcher rounds practice, retry (`same_start=True`), and edit `work/` here. |
| **Dev (Autoresearch Val)** | `splits/dev.json` | `Seen_5..6` (2/cat → **8 garments**) | Fixed dev seeds (`1000..1003`, 4/garment → **32 fixed trials**, 8 per category) | Zero-shot verifier runs `python -m work.fold` after every round ($0.00 LLM spend) for keep/revert selection and category-level failure summaries. |
| **Test (Sealed Final Eval)** | `splits/test.json` | **`Seen_7..9` (3/cat → 12) + ALL 8 public `Unseen_*` (2/cat → 8) = 20 untouched garments** (5/cat) | Fresh test seeds (`9000..9009`, 10/garment → **200 trials**, matching Ilia's 10 trials/garment) | **Never touched during autoresearch.** Scored **once** at the end on the frozen champion, paired against Ilia's `lehome_sim` checkpoint on the exact same 200 `(garment, seed)` pairs. |

Why this split is clean:

- **Zero mesh leakage:** No Test garment (`Seen_7..9` or `Unseen_0..1`) ever appears in Train or Dev.
- **Zero pose-distribution skew:** Every split uses LeHome's real seeded random drop distribution across full `x`, `y`, and rotation—fixing the negative-`x` skew exposed by E006a.
- **Two crisp sub-scores vs. Ilia on the 200-trial Test Set:**
  1. **Public Unseen (8 garments × 10 = 80 trials):** Strictly unseen for *both* our library and Ilia's checkpoint.
  2. **Held-Out Seen (`Seen_7..9`, 12 garments × 10 = 120 trials):** Unseen for our library (and in Ilia's training set, so matching him there is an even stronger result).

## The autoresearch loop

Modeled directly on Karpathy's `autoresearch` loop (fixed-budget research round → deterministic validation score → keep or discard → log to `results.tsv`):

```text
Round 0:
  champion = E006 Job 13 work/ (eeb2d6d)
  champion_score, dev_report = eval_dev(champion)   # 32 trials, $0 LLM
  record Round 0 in autoresearch/results.tsv

For round = 1 .. N (stop when dev_score >= target, 3 rounds plateau, or spend cap hit):
  1. Select practice target from splits/train.json:
     - Curriculum picks the lowest-scoring Dev category (or cycles through all 4 categories
       once each category has non-zero coverage), using fresh practice seeds across Seen_0..4.
  2. Run Researcher round (~$4–6, 16 episodes × 600 steps, max 3 attempts/start):
     - Inherits `champion` work/ via prior-work.tar (full Git history intact) plus a sanitized
       `dev-report.md` (per-category Dev pass rates, step counts, failure modes, and 2-line
       notes from any discarded rounds—no scorer internals, no Dev/Test garment poses).
     - Consolidator cleans work/, runs offline tests, commits candidate work/.
  3. Run Zero-Shot Dev Verifier on candidate work/ ($0.00 LLM spend, ~15–20 min):
     - Executes `python -m work.fold` (unannounced garment type, 600-step cap, 1 episode each)
       on all 32 fixed Dev trials in splits/dev.json.
  4. Keep / Discard decision:
     - KEEP (promote candidate → champion) if overall dev_score strictly improves (or ties
       with lower median steps and <= instability) AND no previously solved category drops
       by more than 1 trial (regression guard).
     - DISCARD otherwise: keep `champion` unchanged, append a 3-line summary of the failed
       attempt to `autoresearch/failed-lessons.md` so later rounds avoid repeating it.
  5. Append row to `autoresearch/results.tsv`:
     round, commit, model, target, dev_overall, pant_short, pant_long, top_short, top_long,
     median_steps, unstable, cost_usd, decision (KEEP/DISCARD).
```

### What `work.fold` must learn across rounds

1. **Pose-invariant shorts (fixing E006a):** Geometry-adaptive wrist roll (function of approach heading / edge normal instead of fixed `±1.08`), safe one-arm retry that doesn't drop the held arm, and post-carry cuff verification/repair within remaining steps.
2. **Garment classification (unannounced category):** Distinguish `pant_short`, `pant_long`, `top_short`, and `top_long` from overhead depth + RGB silhouette (aspect ratio, sleeve/leg geometry) before choosing a folding recipe.
3. **Clean release + multi-step folding:**
   - `pant_long`: leg-on-leg fold, clean jaw open & retreat, then ankles-to-waistband fold.
   - `top_short` & `top_long`: left & right sleeves inward, clean releases, then bottom hem up to shoulders without gathering the sides.
4. **Cross-category regression safety:** Offline fixture + geometry tests covering all 4 categories in `work/tests/`, plus the 32-trial zero-shot Dev suite guarding against regressions every round.

## Final sealed Test Set evaluation (two deployment modes vs. Ilia)

Once the autoresearch loop stops, freeze the final `champion` `work/` and evaluate it **once** on `splits/test.json` (200 trials, 600-step cap, unannounced garment type) in **two modes** alongside two baselines:

| System | Test-time LLM? | What it measures |
|---|---|---|
| **1. Evolved `work.fold` (zero-shot)** | None ($0.00/trial) | Pure autonomous code performance, speed, and cost directly against a trained VLA. |
| **2. Frozen `work/` + test-time agent fallback** | Fresh agent, 1 episode, 600 steps, `--no-consolidate` | Agent runs `work.fold` first (~180–350 steps on normal starts) and only intervenes visually if a garment lands in an unusual pose or slips with steps remaining. |
| **3. Ilia Larchenko `lehome_sim` checkpoint** | None (VLA policy) | Reference specialist policy on the **exact same 200 `(garment, seed)` pairs** and 600-step cap. |
| **4. Empty `work/` + fresh agent (control subset)** | Fresh agent, 1 episode, 600 steps | Ablation quantifying the lift of the evolved `work/` library over starting from scratch (e.g., 40-trial stratified subset: 10 per category). |

Report overall and per-category success rates (with uncertainty clustered by garment), split into **Public Unseen (80 trials)** vs. **Held-Out Seen (120 trials)**, median steps to fold, wall time, API cost per garment, and infrastructure failures—with full disclosure of the worded fold descriptions and grasp hint in `TASK.md`.

## Budget & rollout plan

- **Pilot (before automating):**
  1. Run **Round 0** zero-shot Dev eval on Job 13's `eeb2d6d` (`splits/dev.json`, 32 trials, $0 LLM spend) to establish the multi-category baseline.
  2. Run **1–2 pilot rounds** via `scripts/autoresearch.py` (Round 1: fix positive-`x` shorts; Round 2: add `Pant_Long_Seen_0` multi-step fold + classifier) to confirm the keep/revert mechanics before letting the loop run unattended.
- **Full autoresearch budget estimate:** ~10–15 rounds × ~$4–6/round with `claude-fable-5-2` = **~$50–80 LLM spend** + ~6–10 hours of L4 GPU time (~$5–10), with a hard global spend cap in `autoresearch.py`.

## Code modifications required

1. **`scripts/sim-observer.py` — Reproducible per-episode seeded poses:**
   - Currently rewinds `env.garment_rng` to episode 0's RNG state on every `/next_task`, so without explicit `initial_pose` every episode repeats seed 0's pose.
   - Change: when `/next_task` specifies a `seed` (and no `initial_pose`), reseed `env.garment_rng` deterministically from `(garment_name, seed)`. This gives full-workspace LeHome poses across all 4 categories while keeping `same_start=True` exact!
2. **`laundry_robot/bridge.py` — Task-manifest support (`--tasks`):**
   - Extend `Session` to accept a list of task dicts (`[{"garment", "kind", "seed", "pose"?}, ...]`) in addition to the existing single-garment `--garment/--kind/--pose` flags (100% backwards-compatible).
   - Expose `garment_name`/`garment_type` only on the simulator's `/next_task` (never to the actor!), keeping garment category hidden from `work.fold` and the agent.
3. **`scripts/run-eval-work.sh` & `scripts/submit-practice.py` — Multi-garment zero-shot suite (`--eval-suite`):**
   - Accept a split manifest JSON (`splits/dev.json` or `splits/test.json`), group by garment if Isaac requires a fresh launch per garment mesh (or stream through one bridge if `/next_task` switches meshes cleanly), and emit a structured `suite-summary.json` (overall score, per-category rates, median steps, failure modes) plus a sanitized `dev-report.md`.
4. **`scripts/practice-agent.py` & `scripts/run-practice.sh` — Context handoff & Eval-Agent mode:**
   - Allow passing an optional read-only `dev-report.md` into the practice workspace (copied alongside `TASK.md`, outside `work/`) so each Researcher round sees the latest Dev scores and past discarded lessons.
   - Add an `--eval-agent` kickoff prompt mode (1 episode, no resets, `--no-consolidate`, instructing the agent to run `python -m work.fold` first and only step in if it fails) for Test Set mode #2.
5. **`scripts/autoresearch.py` — Outer Karpathy loop:**
   - ~150-line local driver that tracks `champion` `work/`, invokes `submit-practice.py` for Researcher rounds and `--eval-suite` Dev verification, applies the KEEP/DISCARD rule with per-category regression guard, updates `autoresearch/results.tsv` and `autoresearch/failed-lessons.md`, and stops on target score, plateau, or global spend cap.
6. **Matched Ilia baseline script (`scripts/eval-ilia-suite.sh`):**
   - Runs Ilia's released `lehome_sim` checkpoint on the exact `(garment, seed)` pairs in `splits/test.json` at 600 steps for a 100% paired head-to-head comparison.
