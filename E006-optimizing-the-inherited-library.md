# E006: optimizing the inherited library under 600 steps

[E005](E005-a-library-across-starts.md) proved a single coding-agent session can fold all 8 distinct practice starts of `Pant_Short_Seen_0` and leave a clean, camera-driven, offline-tested library in `work/` (`2bf8865`). However, E005 ran with a 1,500-step budget: only **1 of 8** starts folded under LeHome's 600-step policy cap (start 3 at 269 steps), only **4 of 8** folded on the first attempt, and only **1 of 8** (start 5) ran fully automatically without the agent manually picking pixels or triggering custom repairs.

Before spending evaluation runs on held-out starts with a library we already know exceeds 600 steps, **E006 runs one second-generation optimization round**. A fresh agent inherits E005's Git-backed `work/` repo and is tasked with making the library fast, reliable on attempt 1, and autonomous under a hard **600-step per-episode budget**.

Can a second agent inheriting E005's `work/` repo refactor, speed up, and harden it—using only the same 8 practice starts—so it folds across starts reliably on the first try and under 600 steps?

Wait for Nathan's go-ahead before launching cloud jobs.

| | |
|---|---|
| Status | Ran twice on 2026-12-02 UTC: **GPT-6.2 Sol** (Job 12, `1913631`): **0/8** starts folded; **Claude Fable 5.2** (Job 13, `ce8f253`, medium reasoning): **6/8 starts folded (6/6 consecutive once fixed), 100% autonomous, 179–299 steps** (median 179 steps!). Ready for held-out shorts evaluation. See [Result](#result) and [Paired run: Claude Fable 5.2](#paired-run-claude-fable-52-job-13) |
| Controller | rho-agent (pinned `d8c4176`) with `gpt-6.2-sol`, medium reasoning, plus post-episode consolidation (same as E005) |
| Run | One optimization session on `Pant_Short_Seen_0`: the same 8 practice starts (`starts/pant_short_seen_0-practice.json`), **16 episodes of 600 actions**, up to 3 attempts per start (`same_start=True`) |
| Starts with | Frozen `work/` from E005 (`results/laundry-practice-20261202T0320Z-job-11/practice-20261202T032419Z/work/`, commit `2bf8865`), including Git history, 7 silhouette fixtures, and 10 offline unit tests |
| Limits | $8 of model spend, 150 minutes, 500 model calls |

## Why optimize before held-out evaluation

1. **Tests multi-generation inheritance directly.** E004b failed because E004 saved a recording. E005 produced a genuine software repo with Git history, fixtures, and unit tests. E006 is the first real test of whether Agent 2 can pick up Agent 1's codebase, diagnose its bottlenecks, and leave a measurably stronger library without regressing.
2. **Matches LeHome's 600-step headline budget.** Organizer demonstrations fold shorts in 128–216 steps, and E005 episode 7 already folded start 3 in **269 steps** (162 approach/scoop + 37 test lift + 70 arc). Setting the hard episode cap to **600 steps** gives more than 2× headroom for a clean pass plus a quick recovery, while forcing the agent to eliminate the slow 1,100–1,400-step multi-repair loops rather than relying on a 1,500-step cushion.
3. **Faster and cheaper wall time.** Even 16 full 600-step episodes cap total actions at 9,600 (fewer than E005's 14,236 actions across 13 episodes), keeping expected cost around $3–5 and wall time under ~60 minutes.
4. **Zero evaluation leakage.** E006 practices exclusively on the same 8 practice starts (`starts/pant_short_seen_0-practice.json`, demos 1, 2, 4–9). All held-out starts (`starts/pant_short_seen_0-held-out.json`, especially untouched demos 11–19), all other `*_Seen_*` garments, and all 8 public `*_Unseen_*` garments remain completely untouched.

## What changes from E005

| | E005 | E006 |
|---|---|---|
| Starting `work/` | Empty Git repo | E005's `work/` repo (`2bf8865`, 10 commits, 7 fixtures, 10 offline tests) |
| Action budget per episode | 1,500 | **600** (LeHome policy cap) |
| Episodes | 14 (max 3 attempts/start) | 16 (max 3 attempts/start) |
| Session objective | Fold across starts and build a library from scratch | Optimize the inherited library for **first-try, autonomous folds under 600 steps** across all 8 starts |
| Model, reasoning, client, scorer | `gpt-6.2-sol`, medium, same client & bridge | Unchanged |

Holding the model, starts, client, and scorer fixed isolates the effect of second-generation inheritance plus the 600-step optimization objective.

## What the agent is told

Rather than adding a one-off prompt override, the real evaluation bar now lives permanently in [TASK.md](TASK.md) (and the standard inherited-library kickoff in `scripts/practice-agent.py`), so every future session knows the target from turn 1:

- **Final evaluation bar in `TASK.md`:** Unseen starts and garments are evaluated with **1 episode per garment (no resets) and a 600-step budget**, so methods should aim for reliable, **first-try autonomous folds well under 600 steps (ideally 200–450 steps)** without relying on manual pixel-picking.
- **Inherited-library framing in `practice-agent.py`:** Tells the agent to read `work/README.md` and `git -C work log`, identify where the current library falls short (step count, first-try reliability, autonomy without manual pixel picks, or new starts/garments), and refactor, speed up, or extend it cleanly.
- Combined with `--budget 600` (`r.spec()["action_budget"] == 600`) and E005's honest `work/README.md` (which reports 719–1,409 steps and 7/8 manual overrides), the optimization goal is completely self-evident without custom per-experiment prompting.

## What to measure against E005

| Metric | E005 baseline (`1,500`-step budget) | What E006 should improve |
|---|---|---|
| Distinct starts folded (out of 8) | 8/8 | Maintain 8/8 under 600 steps |
| Starts folded in **≤600 steps** | **1/8** (start 3 at 269) | **≥6/8** (target 8/8) |
| **First-try** folds (attempt 0, no retry) | **4/8** (starts 0, 4, 5, 6) | **≥6/8** |
| **Fully autonomous** folds (no manual `--edge`/`--land` overrides) | **1/8** (start 5) | **≥5/8** |
| Median steps on successful folds | 1,109 | **<450** |
| Simulator instability (`simulator_unstable`) | 0 / 13 episodes | 0 |
| Offline regression tests in `work/tests/` | 10 passing | All passing, covering new changes |

## What each outcome says (and next gate)

| Outcome | Meaning | Next step |
|---|---|---|
| **≥6/8 starts folded ≤600 steps**, mostly first-try and autonomous | Multi-generation optimization works; the library is fast enough for LeHome's real budget | Freeze E006 `work/` and run **E006a: Held-out shorts evaluation** — fresh 1-episode, 600-step, `--no-consolidate` sessions on untouched `starts/pant_short_seen_0-held-out.json` (demos 11–19) paired against an empty-`work/` control |
| **Folds ≤600 steps, but still needs manual pixel picking or retries** | Speed is fixed, automatic edge selection/grasp robustness is still the bottleneck | Run the held-out check to measure agent-in-the-loop transfer vs. empty `work/`, and consider `reasoning_effort=high` or `gpt-6.2-astra` for an autonomy-focused pass |
| **Few starts fold under 600 steps, or regression vs. E005** | 600 steps leaves too little room to debug, or Agent 2 broke working E005 primitives | Inspect `git -C work diff 2bf8865..HEAD` and episode replays to separate planning speed vs. grasp-slip regressions before spending on held-out eval |

## Harness changes for E006

- **`TASK.md` & `scripts/practice-agent.py`:** Permanently state the 600-step, 1-episode, autonomous evaluation bar and direct sessions inheriting `work/` to diagnose and close gaps in step count, first-try reliability, and autonomy.
- **`--budget` option** (default `1500`) in `scripts/submit-practice.py`, `sky/lehome-practice.yaml`, and `scripts/run-practice.sh` (previously hardcoded to `--budget 1500` in `run-practice.sh`).

## Result

2026-12-02 UTC, code at `1913631` (SkyPilot Job 12). Results, logs, `work/` (`7ef3a0b`), and 16 replay videos (`replay-episode-0.mp4` .. `replay-episode-15.mp4`) are in `results/laundry-practice-20261202T1532Z-job-12/practice-20261202T153450Z/`.

| | E005 (1,500-step budget) | E006 (600-step budget, inherited E005 `work/`) |
|---|---|---|
| Distinct starts folded | **8 / 8** | **0 / 8** |
| Episodes where 1 of 2 close conditions passed | 11 / 13 | 10 / 16 (waistband on 8, leg hems on 2; never both) |
| Closest near-miss | — | Start 3 (ep 8): waistband `0.24`, leg hems `1.10` |
| `simulator_unstable` endings | 0 / 13 | 2 / 16 (ep 11 at step 113, ep 13 at step 435) |
| Total actions | 14,236 (13 episodes) | 7,764 (16 episodes) |
| Spend & wall time | $3.96 actor + $0.16 consolidator ($4.12, ~66 min) | **$3.09 actor + $0.14 consolidator ($3.23, ~35 min)** |
| Offline tests in `work/` | 10 passing | **20 passing** |

### Episode-by-episode breakdown

| Ep | Start (Demo) | Att | Outcome | Steps | Min distances (waist, legs) | Conditions met |
|---:|---|---:|---|---:|---|---|
| 0 | 0 (demo 1) | 0 | reset | 535 | 1.53, **0.83** | Leg hems |
| 1 | 0 (demo 1) | 1 | reset | 199 | 1.68, 1.65 | Neither |
| 2 | 0 (demo 1) | 2 | reset | 581 | **0.69**, 1.62 | Waistband |
| 3 | 1 (demo 2) | 0 | reset | 438 | 1.41, 1.27 | Neither |
| 4 | 1 (demo 2) | 1 | reset | 504 | 1.56, 1.41 | Neither |
| 5 | 1 (demo 2) | 2 | reset | 588 | **0.37**, 1.29 | Waistband |
| 6 | 2 (demo 4) | 0 | reset | 581 | **0.26**, 1.28 | Waistband |
| 7 | 2 (demo 4) | 1 | reset | 599 | 1.60, **0.84** | Leg hems |
| 8 | 3 (demo 5) | 0 | reset | 581 | **0.24**, 1.10 | Waistband (legs 0.10 away) |
| 9 | 3 (demo 5) | 1 | reset | 581 | **0.21**, 1.54 | Waistband |
| 10 | 4 (demo 6) | 0 | reset | 438 | 1.51, 1.51 | Neither |
| 11 | 4 (demo 6) | 1 | `simulator_unstable` | 113 | 1.68, 1.62 | Neither |
| 12 | 5 (demo 7) | 0 | reset | 438 | 1.36, 1.38 | Neither |
| 13 | 5 (demo 7) | 1 | `simulator_unstable` | 435 | **0.38**, 1.53 | Waistband |
| 14 | 6 (demo 8) | 0 | reset | 597 | **0.70**, 1.55 | Waistband |
| 15 | 7 (demo 9) | 0 | budget | 600 | **0.62**, 1.59 | Waistband |

### Diagnosis: why 0/8 folded

1. **The 600-step cap exposed E005's hidden bottleneck (cuff retention on automatic first picks).** In E005, automatic first-pass grasps *also* routinely dropped or missed the cuff—E005 reached 8/8 only because 1,500 steps allowed 2–3 slow repair rounds (719–1,409 steps). In E006, the waistband folded cleanly on **7 of 8 starts** (`0.21–0.70`), but the distal cuff slipped mid-arc almost every time, leaving room for at most one rushed repair inside 600 steps.
2. **Aggressive compression caused slips and instability.** Agent 2 immediately wrote a new `--compact` 289-step fold pipeline (`shorts_policy.py` + `relief.py`, `289` initial + `292` repair = `581` steps) and spent all 16 episodes iterating on it instead of reproducing a working fold first and speeding it up incrementally. Faster/shallower bare-table repairs also triggered the 2 `simulator_unstable` episodes (0 occurred in E005).
3. **Why E006's `work/` is still informative:** The agent cleanly preserved E005's modules, added depth-relief ledge detection (`relief.py`) and preflighted `shorts_policy.py`, expanded offline tests from 10 to 20, and diagnosed the core physics failure accurately in `work/README.md`: a vertical test-lift depth count is not proof of a clamp that survives lateral transport tension.
4. **Harness note found on the way:** SkyPilot's `workdir` sync excludes `.git/` directories by default, so `prior-work/.git` from E005 was stripped before reaching the VM (E006 saw all inherited files and `README.md`, but `git -C work log` started fresh at `Snapshot inherited work`). Fixed in `8a40068` by archiving `prior-work` into `prior-work.tar` (used in Job 13 below, preserving all 10 E005 commits verbatim).

## Paired run: Claude Fable 5.2 (Job 13)

2026-12-02 UTC, code at `ce8f253` (`rho-agent` `4640915` with Anthropic Messages API backend, `prior-work.tar` preserving E005's full 10-commit Git history). Exact same E006 setup (`Pant_Short_Seen_0`, same 8 practice starts, 16 episodes × 600 steps, inheriting E005's `work/` at `2bf8865`) with `--model claude-fable-5-2 --reasoning-effort medium --max-cost 15`. Results, `work/` (`eeb2d6d`), and 16 replay videos are in `results/laundry-practice-20261202T1631Z-job-13/practice-20261202T163242Z/`.

| Metric | E005 (`gpt-6.2-sol`, 1,500 cap) | E006 Job 12 (`gpt-6.2-sol`, 600 cap) | E006 Job 13 (`claude-fable-5-2`, 600 cap) |
|---|---|---|---|
| Distinct starts folded | 8 / 8 | 0 / 8 | **6 / 8** (**6 / 6** once final code landed!) |
| Folded in **≤600 steps** | 1 / 8 | 0 / 8 | **6 / 8** (179–299 steps) |
| **Fully autonomous** folds (no pixel picks) | 1 / 8 | 0 / 8 | **6 / 6** successes (**100% autonomous**) |
| **First-try** folds after final code (`ea0695c`) | — | 0 | **5 / 5** (starts 4, 5, 6, 7, and 0 revisit in 179–209 steps) |
| Median steps on successful folds | 1,109 | — | **179** (organizer demos: 128–216!) |
| `simulator_unstable` endings | 0 / 13 | 2 / 16 | **0 / 16** |
| Spend & wall time | $3.96 + $0.16 ($4.12, ~66m) | $3.09 + $0.14 ($3.23, ~35m) | **$3.30 + $0.74 ($4.04, ~25m)** |

### Episode-by-episode breakdown (Job 13, Claude Fable 5.2)

| Ep | Start (Demo) | Att | Outcome | Steps | Chunks | Min distances (waist, legs) | Wall time | Notes |
|---:|---|---:|---|---:|---:|---|---:|---|
| 0–2 | 0 (demo 1) | 0–2 | reset | 575, 502, 438 | 17, 39, 5 | 1.54/0.85, 1.57/1.65, 1.06/1.44 | 223, 184, 141 s | Diagnosed unmirrored left roll and roll-0 bulldozing |
| 3–5 | 1 (demo 2) | 0–2 | reset | 255, 218, 218 | 3, 5, 5 | 1.47/1.35, 1.47/1.34, 1.52/0.89 | 92, 74, 69 s | Used before carry-arc fix; never re-tested with final code |
| 6–8 | 2 (demo 4) | 0–2 | reset | 314, 254, 254 | 4, 3, 3 | 1.55/0.30, 1.48/0.38, 1.48/0.40 | 92, 62, 82 s | Both corners carried cleanly; landed 3–4 cm short before overshoot |
| 9 | 3 (demo 5) | 0 | reset | 254 | 3 | 1.64, 0.21 | 71 s | Added one-arm retry + overshoot (`ea0695c`) |
| 10 | 3 (demo 5) | 1 | **success** | **299** | 4 | **0.88, 0.25** | 55 s | Autonomous; one-arm retry recovered missed waist corner |
| 11 | 4 (demo 6) | 0 | **success** | **209** | 2 | **0.93, 0.50** | 40 s | **First try, 100% autonomous** (`python -m work.fold`) |
| 12 | 5 (demo 7) | 0 | **success** | **179** | 2 | **0.39, 0.41** | 34 s | **First try, 100% autonomous** |
| 13 | 6 (demo 8) | 0 | **success** | **179** | 2 | **0.86, 0.83** | 34 s | **First try, 100% autonomous** |
| 14 | 7 (demo 9) | 0 | **success** | **179** | 2 | **0.54, 0.34** | 35 s | **First try, 100% autonomous** |
| 15 | 0 (demo 1) | 0 | **success** | **179** | 2 | **0.42, 0.44** | 34 s | **First try on revisit, 100% autonomous** |

### Why Claude Fable 5.2 succeeded where GPT-6.2 Sol stalled

Instead of compressing a broken grasp into a hurry-up repair loop, Claude Fable 5.2 diagnosed **three physical root causes** in E005's inherited code (`work/fold.py` + `work/grasp.py`):

1. **Mirrored wrist roll (`left -1.08, right +1.08`):** E005 used `+1.08` on both arms, causing the unmirrored left arm to push the waistband corner away rather than scoop it. Mirroring fixed left-arm acquisition.
2. **Slack-limited carry arc (`peak <= 0.6 × distance_to_axis`):** E005's arc rose higher than the cloth slack between the grip and fold hinge, pulling the fabric straight out of the jaws mid-carry. Capping peak height eliminated mid-carry slips across all subsequent starts.
3. **One-arm retry + 3.5 cm landing overshoot:** If one arm misses `control.lifted_pixels`, only that arm re-scoops while the other holds (recovered start 3 in 299 steps). Aiming 3.5 cm past the mirror point compensates for trailing-edge tuck.

### Honest caveats & next step

- **Starts 1 and 2 were never re-run with the final `ea0695c` code** (all 16 episodes ran out right after start 0 folded on revisit).
- **No short-landing recovery yet:** Fable 5.2 deleted E005's supervised repair tools (`shorts.py`, `run_shorts.py`, `align_layer.py`, still recoverable from commit `2bf8865` in `work/`'s Git history) and left no autonomous flap-repair fallback if a fold lands short.
- **Same gripper-release caveat:** `success` latched during the carry (grips `-0.17, -0.17`) before opening jaws, as in E004/E005.
- **Ready for held-out shorts evaluation (E006a):** Freeze `work/` at `eeb2d6d` (`results/laundry-practice-20261202T1631Z-job-13/practice-20261202T163242Z/work`) and evaluate on untouched held-out starts (`starts/pant_short_seen_0-held-out.json`, demos 11–19) and/or a second shorts mesh (`Pant_Short_Seen_1`) under a 1-episode, 600-step budget!

## Launch command

```bash
~/.local/share/uv/tools/skypilot/bin/python scripts/submit-practice.py \
  --garment Pant_Short_Seen_0 --kind pant_short \
  --starts starts/pant_short_seen_0-practice.json \
  --episodes 16 --max-attempts-per-start 3 --budget 600 \
  --prior-work results/laundry-practice-20261202T0320Z-job-11/practice-20261202T032419Z/work
```
