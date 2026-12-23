# Experiments

Chronological record of experiments building and evaluating coding-agent garment folding on the [LeHome Challenge](https://github.com/lehome-official/lehome-challenge) simulator (Isaac Sim 5.1, two SO-101 arms, overhead RGB+depth, two wrist RGB cameras).

| ID | Experiment | Model / Mode | Key Result |
|---|---|---|---|
| [E001](E001-rho-agent-on-lehome.md) | First end-to-end trial on `Top_Long_Seen_0` | `gpt-6.2-sol` | End-to-end Isaac bridge verified; 0 folds (position-only IK, no resets) |
| [E002](E002-practice-with-resets-and-grasp-feedback.md) | Resets, wrist cameras, orientation IK & `cartesian_path` | `gpt-6.2-sol` | Saved reusable perception/IK helpers; 0 folds on long-sleeved top |
| [E002a](E002a-starting-from-saved-files.md) | Inheriting E002's saved files on `Top_Long_Seen_0` | `gpt-6.2-sol` | Faster setup from inherited `work/`, still blocked on flat-cloth pinch |
| [E003](E003-shorts.md) | Simpler single-fold garment (`Pant_Short_Seen_0`) | `gpt-6.2-sol` | Confirmed shorts asset; top-down pinch still slid off flat cloth |
| [E003a](E003a-replaying-demonstrations.md) | Replaying official LeHome shorts demonstrations | Replay (no LLM) | Confirmed demonstrations fold cleanly in ~180–260 steps |
| [E003b](E003b-why-the-pinch-fails.md) | Diagnosing flat-cloth grasping from demos | Diagnostic | Identified table-edge scoop geometry (one jaw under edge before closing) |
| [E004](E004-grasp-hint.md) | Adding one-sentence edge-scoop hint to `TASK.md` | `gpt-6.2-sol` | **First autonomous fold** of `Pant_Short_Seen_0` |
| [E004a](E004a-starting-from-the-fold.md) | Inheriting E004's files on the same start | `gpt-6.2-sol` | Repeated the fold on episode 1 |
| [E004b](E004b-saved-files-new-start.md) | Inheriting E004's files on a moved start (demo 3) | `gpt-6.2-sol` | 0 folds — hardcoded coordinates did not transfer to shifted pose |
| [E005](E005-a-library-across-starts.md) | Multi-start practice + Git-backed `work/` + consolidator | `gpt-6.2-sol` (1,500-step cap) | **8/8 distinct starts folded** (13/14 episodes, median 1,109 steps, \$4.12) |
| [E006](E006-optimizing-the-inherited-library.md) | Optimizing E005's `work/` under LeHome's 600-step cap | `gpt-6.2-sol` vs `claude-fable-5-2` | Sol: **0/8** (\$3.23). **Fable 5.2: 6/8 (6/6 consecutive once fixed)**, 100% autonomous in **179–299 steps** (median 179, \$4.04) |
| [E006a](E006a-zero-shot-held-out-shorts.md) | Zero-shot eval of frozen Job 13 `work.fold` on held-out starts | Zero-shot code (\$0.00 LLM) | **4/10 folded** (3/9 virgin) in 179 steps; sharp spatial boundary (`10/10` at `x ≤ -0.017 m` vs `0/8` at `x ≥ -0.012 m`) |
| [E007](E007-autoresearch-all-garments.md) | Clean-slate multi-garment autoresearch across all 4 categories | `claude-fable-5-2` + zero-shot Dev verifier | **21/32 (65.6%)** zero-shot Dev from empty `work/` (\$24.28): `pant_short` **8/8** (89 steps), `top_long` **7/8**, `top_short` **6–7/8**, `pant_long` **1/8** in R3; continued in E007a |
| [E007a](E007a-fable-from-r3.md) | Continuing E007 from Round 3 (`9271db1`) with simulator watchdog | `claude-fable-5-2` + zero-shot Dev verifier | **22/32 (68.8%)** best Dev (R3, \$21.68 over 5 rounds, 0 unstable): `pant_short` **40/40**, untouched tops varied **10–13/16**, `pant_long` stayed **0–1/8** on Dev (overfit `length < 0.37 m` cutoff in R1–4; drag slip in R5) |
| [E009](E009-trousers-from-e007a.md) | Two trouser-only rounds from E007a's library, with scorer readings and trouser demonstrations in practice | `claude-fable-5-2` + zero-shot Dev verifier | `pant_long` **0/8** then **1/8** on Dev (\$8.22). Diagnosis: the simulator graded trousers on 7 conditions vs the competition's 4 (rescoring old Dev runs: `3/64` → `6/64`); dominant Dev failure is the near-leg ankle not reaching the waistband; landmarks mapped from the asset files |
| [E010](E010-fable-from-scratch.md) | From an empty `work/` again, with official trouser scoring, the conditions and landmarks in `TASK.md`, per-trial Dev readings and all 500 demonstrations | `claude-fable-5-2` + zero-shot Dev verifier | Round 5 reached **25/32 (78.1%)** on Dev, including **7/8 long trousers**. Round 6 paused after 30/48 practice episodes, before Dev. **\$31.88** total model spend. |
| [E011](E011-codex-local.md) | From scratch with local Codex and remote Train simulation | `codex-local` + frozen Dev verifier | Prepared, unlaunched. One round of 48 Train episodes and 32 Dev starts planned. |

## Laundry simulation

[Two-shirt basket extraction](basket-extraction.md) compares NeDO and Newton VBD on the CPU, independently of LeHome. NeDO made one clean transfer in five dropped loads and three in five prepared starts. Watch both solvers on the same drop (local `media/basket-drop.mp4`).

[Reference extraction controller](extraction-controller.md) compares a depth-guided pinch with force feedback against the fixed motion on 20 unseen two-shirt drops. It also records clean training demonstrations on separate loads.

[Cloth settling rerun](extraction-settling.md) revisits those same 20 loads with more solver iterations during the drop. All 20 pass the initial strain screen. Clean guided transfers rise from 7 to 10 and controlled transfers fall from 15 to 12. The motion audit highlights limitations of the block gripper.
