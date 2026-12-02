# Harness, Client, and Library-Handoff Upgrades (2026-12-01)

Summary of improvements made prior to re-running [E005](../experiments/E005-a-library-across-starts.md), motivated by lessons from E001–E004b and the aborted E005 launches.

## Motivation

- **Recording vs. generalization trap (E004 → E004b → E005):** Repeating one start across all episodes incentivized hardcoded `.npy` joint replays, whereas advancing to a new start on *every* reset confounds physics/grasp debugging with garment-pose changes.
- **Workspace bloat across handoffs (E002a, E004, E004b):** Mixing debug PNGs, throwaway probe scripts, and raw trajectory dumps into `work/` grew the inherited folder to 180–279 files, polluting successor sessions' context and leaving no history of edits.
- **Abrupt session termination:** Sessions stopped without warning on turn/budget limits, preventing the agent from tidying `work/` and updating documentation before handoff.
- **Simulator crash handling (E005 launches 1–2):** When Isaac Sim exited unexpectedly, the bridge never learned of the crash, kept reporting stale `episodes_left`, and hung `reset()` until timeout.
- **Client/kinematics friction:** Every session spent turns working around slow finite-difference tilt IK, lack of interpolated tilt/roll/gripper in `cartesian_path`, lack of visual feedback on `done` frames, misleading `gripper_load` guidance on thin cloth, and undocumented SO-101 jaw/roll conventions.

## Changes by Area

### 1. Bridge & Reset Semantics (`laundry_robot/bridge.py`)
- **Decoupled retry vs. advance:** `Session` now supports a pool of distinct starts (`poses`) with `max_attempts_per_start` (default `3`).
  - `r.reset()` advances to the next unfolded start (wrapping cleanly when `episodes > len(poses)`).
  - `r.reset(same_start=True)` retries the exact same start up to the per-start attempt cap, and raises once that start has folded (`success` always forces moving to another start).
  - Observations and `r.spec()` expose `start_index`, `start_attempt`, `starts_total`, `starts_folded`, `can_retry_same_start`, `starts`, `varied_starts`, and `max_attempts_per_start`.
- **Simulator-exit propagation:** Added simulator-private `/sim_exited` endpoint so a simulator crash/exit immediately finishes the session (`simulator_exited*`, `episodes_left: 0`) and unblocks any waiting actor call.
- **Terminal observations on `done`:** `success` and `budget` terminal responses now include the last valid camera images, depth, and joint state (with no `frame` to submit). `simulator_unstable` and crash endings omit them.
- **CLI:** `--pose` now accepts any multiple of 6 numbers (fixed or varied starts) and `--max-attempts-per-start` was added.

### 2. Kinematics & Robot Client (`laundry_robot/kinematics.py`, `laundry_robot/client.py`, `laundry_robot/png.py`)
- **Analytical tilt Jacobian:** Replaced finite-difference Jacobian evaluation in `absolute_target` with an exact analytical Jacobian for `tilt`, significantly speeding up tilt-constrained IK and `cartesian_path`.
- **IK failure diagnostics:** `absolute_target` now reports the closest position error (mm) and tilt error (deg) achieved across seeds when unreachable.
- **Interpolated Cartesian paths:** `cartesian_path` now accepts `tilt`, `roll`, and `gripper` as either a scalar (held constant), a `(start, end)` pair interpolated smoothly along the path (`None` = starting value), or a per-arm dict.
- **Direct RGB decoding & terminal annotations:** Added `decode_rgb` (`png.py`) and `Robot.rgb(obs, camera)` (`client.py`). Updated `Robot.reset(same_start=False)` and annotated terminal observations with `grippers` / `grippers_world` when `joints` are present.

### 3. Workspace Layout, Git-Backed `work/`, and Runner Loop
- **`scripts/prepare-actor.sh`:**
  - Creates ephemeral `scratch/` alongside persistent `work/`.
  - Initializes `work/` as a Git repository (`__pycache__/` and `*.pyc` in `.gitignore`), preserving `.git` history across carried-over sessions and creating a baseline snapshot commit so each agent starts with a clean working tree.
- **`scripts/run-practice.sh`:**
  - Wraps `run-agent-sim.sh` so any simulator exit POSTs to `/sim_exited` on the bridge.
  - Excludes `.git` from `prior-work.sha256` while still copying `work/.git` into and out of the workspace.
  - Passes `--max-attempts-per-start`, `LAUNDRY_REASONING_EFFORT`, and `LAUNDRY_CONSOLIDATE`, and collects `consolidation-result.json`.
- **`scripts/practice-agent.py`:**
  - Detects inherited files cleanly (ignoring `.git` and `.gitignore`).
  - Reframes varied-start kickoff prompts around folding across as many distinct starts as possible with reusable code in `work/` instead of stopping after the first fold.
  - Adds a CPU-only **post-episode consolidation pass** (up to 25 turns, capped at \$1.50 and 15 minutes from remaining budget; disabled via `LAUNDRY_CONSOLIDATE=0`) that reviews `work/` and `scratch/`, removes throwaway scripts/recordings, updates `work/README.md`, runs offline tests, and commits the cleaned repo.
- **`scripts/submit-practice.py` & `sky/lehome-practice.yaml`:**
  - Added `--episodes` override alongside `--starts`, `--max-attempts-per-start`, `--reasoning-effort` (`low`/`medium`/`high`), and `--no-consolidate`.

### 4. Agent Brief & Documentation (`TASK.md`, `E005-a-library-across-starts.md`)
- Removed the misleading `gripper_load` grasp-detection recommendation for thin cloth in favor of lift + overhead depth/camera checks.
- Documented SO-101 jaw/roll conventions (fixed vs. moving jaw, `roll=0` vs. `±π/2`, fingertip vs. hardware clearance, table-contact instability).
- Documented `r.rgb`, interpolated `cartesian_path`, terminal `done` frames, `r.reset(same_start=True)` vs. `r.reset()`, `scratch/` vs. git-backed `work/`, and saving lightweight observation fixtures in `work/fixtures/` for fast offline regression testing.
- Updated [E005-a-library-across-starts.md](../experiments/E005-a-library-across-starts.md) with the new capabilities and suggested launch command.

## Verification

- `tests/test_bridge.py` and `tests/test_kinematics.py`: added tests for `same_start` retries, per-start attempt caps, skipping folded starts on advance, `/sim_exited` teardown, terminal observations on `success`/`budget` vs. `simulator_unstable`, `cartesian_path` interpolation for `tilt`/`roll`/`gripper`, IK failure diagnostics, and `Robot.rgb`.
- Full test suite: `23/23` tests pass (`.venv/bin/python -m unittest discover -s tests -v`).
- Verified `bash -n` on `prepare-actor.sh`, `run-practice.sh`, and `run-agent-sim.sh`, `py_compile` on all modified Python files, and end-to-end `prepare-actor.sh` workspace creation + Git history carry-over.
- Note: `scripts/submit-practice.py` archives `HEAD`, so these changes must be committed before launching a SkyPilot job.

## Evaluation Split & Leakage Discipline

To avoid training the `work/` library on the evaluation set across multi-stage practice:

1. **Reserve all 8 public `*_Unseen_*` garments** (2 per category) strictly for final held-out evaluation—never use them in any practice session.
2. **Split `*_Seen_*` garments cleanly** (e.g., practice only on `Seen_0..4`; hold out `Seen_5..9` + all public `Unseen_*`) so evaluation tests genuinely unseen meshes, cuts, and colors/patterns.
3. **Freeze `work/` during evaluation:** fresh session per trial, identical frozen `work/` snapshot, 1 episode per start, `--no-consolidate`, and fresh seeds/disjoint poses.
4. **Matched head-to-head baseline:** compare frozen `work/`, empty `work/`, and Ilia's released `lehome_sim` checkpoint on the exact same held-out garments, starting poses/seeds, and 600-step headline action budget.
5. **No tuning on final held-out results:** use held-out starts on practice garments (`Seen_0..4`) for intermediate dev checks; keep the final `Unseen_*` + `Seen_5..9` suite untouched until scoring a frozen library.
