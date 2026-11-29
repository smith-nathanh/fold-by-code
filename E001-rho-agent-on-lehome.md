# E001: rho-agent folding a garment in LeHome

Can rho-agent, working as a coding agent in a terminal, fold a garment in the LeHome simulator? A second question follows: do files the agent saves during practice help a fresh session fold an unfamiliar garment?

Commands are in the [README](README.md). Wait for Nathan's go-ahead before launching cloud jobs.

This experiment ran once, at commit `9c9d7c1`, and is closed. Its follow-up is [E002](E002-practice-with-resets-and-grasp-feedback.md), which changes the client and the agent's instructions; [TASK.md](TASK.md) now describes E002's version.

| | |
|---|---|
| Status | First practice trial ran end to end in Isaac on 2026-11-29. No fold. See [First run result](#first-run-result) |
| Controller | rho-agent (pinned `d8c4176`) with `gpt-6.2-sol`, medium reasoning, `bash` and `view_image` |
| Simulator | LeHome at `5ea947e`: Isaac Sim, two SO-101 arms, three RGB cameras, overhead depth |
| Reference | Ilia Larchenko's policy: 74.5% on long-sleeved tops, 79.63% overall |
| First run | One gated practice trial on `Top_Long_Seen_0`, seed 0 |

## Design

The agent writes and runs Python against a robot client. The simulator pauses whenever the agent holds an observation, and one call can run a long, smooth motion. The agent is expected to build its own motion and checking functions.

| Considered on 2026-11-28 | Decision | Why |
|---|---|---|
| Inspect Robots standard agent: fixed tools, one motion per model turn | Rejected | The same model scored 65.7% this way and 97.3% in a coding harness on RoboDojo-RC Tier 1. Policies reset every trial, and its Isaac adapter is single-arm |
| Coding harness, as in Robocurve's Codex run | Adopted | Robocurve credits the gain to the model writing its own tools and sending several moves per turn |
| EFE's full harness | Client copied, infrastructure not | Same style, with a documented client rho-agent already succeeded on in E011. Porting LeHome into EFE's task packaging would not help the question |

Sources: [Robocurve's comparison](https://robocurve.org/blog/codex-vs-inspect-robots/) · [Inspect Robots](https://github.com/robocurve/inspect-robots) · [EFE](https://github.com/mll-lab-nu/embodied-first-exam) · [E011](https://github.com/smith-nathanh/rho-agent/blob/fa1d388/experiments/E011-efe-cpu-standard-sol/README.md)

LeHome's evaluator asks a remote policy server for an action at every step. The bridge (`laundry_robot/bridge.py`) is that server and holds each request until the agent submits targets, so LeHome keeps its own reset, physics and success check. `scripts/sim-observer.py` wraps the evaluator to add depth and scene geometry, which LeHome's remote policy does not send.

## What the agent gets

The client, `laundry_robot.Robot`, is modelled on EFE's `rcb_client`.

| Area | Provided | Not provided |
|---|---|---|
| Observation | Joints, three RGB frames, overhead depth, modelled gripper positions, steps and time left | Joint velocities, measured gripper pose |
| Scene | Arm base poses, overhead camera pose and lens, joint limits, in one world frame | Wrist camera calibration, table height |
| Seeing in 3D | `locate`, `pixel`, `cloud`, `to_base`, `to_world` | |
| Kinematics | `fk`, `ik_to`, `ik`, position only | Orientation targets |
| Motion | `submit` up to 300 rows; `joint_path` and `cartesian_path` | |
| Practice | One episode per session | Resets within a session |

The scene geometry is read from the simulator at the start of each episode. The arms and cameras are the same for every garment. Only the garment varies: which one, a few centimetres of position, and up to about 25 degrees of tilt before it is dropped. LeHome's augmentation, which can move cameras and arms, stays off.

Never sent to the agent: the garment's name and type, the scored point indices, thresholds, live check values, and how often the scorer runs.

The agent runs as its own Unix user inside a sandbox. Before any model spend, a pre-check run from inside that sandbox must find the evaluator's logs and working copy unreadable, the simulator and bridge processes invisible, and the cloud metadata service unreachable. Firewall rules limit that user to the bridge port locally. It still has internet access for model calls, so it could download public LeHome material.

## What the agent is told about the fold

LeHome told entrants only "fold the garment on the table". Policies learned the target from demonstrations. The agent has none, so `TASK.md` describes the fold for all four garment types in words and leaves the agent to identify the type from the cameras.

| Garment | What the scorer needs |
|---|---|
| Tops | Sleeve ends meet. Each hem corner meets the same-side shoulder. The two sides stay apart |
| Long trousers | Each ankle meets the same-side waist corner. The waist stays away from the knees |
| Shorts | Waist corners meet and leg hems meet. The waist stays away from the leg hems |

Evidence, gathered on 2026-11-28 from public material:

- **Rule:** LeHome's success checker, which compares six marked points per garment.
- **Landmarks:** the six points plotted on the public meshes, two garments per type.
- **Sequence:** one or two released demonstration episodes per type, consistent with the stage comments in Ilia's code.

Success latches at the first passing check, which this fork runs every 30 steps. There is no hold or release requirement. Released demonstrations average 163 to 332 steps.

## What to disclose with any result

A review on 2026-11-28 judged these fair but worth stating alongside a comparison with trained policies:

- **Worded fold descriptions** stand in for demonstrations and paraphrase the scorer's conditions.
- **Calibration and kinematics** (camera pose, arm bases, joint limits, FK and IK) come from public configuration and match what EFE's standard mode gives coding agents.
- **3,000 actions** give the scorer about 100 looks against a policy's 20. Report success within 600 steps as the headline figure.
- **The `success` ending** tells the agent a fold passed, which it can carry into later practice.
- **First-pass latching** means a fold that passes and then slips still counts, for policies too. A run with `stop_on_success` off would show whether folds hold.
- **Internet access** during the session.

The agent is also handicapped relative to a policy: no demonstrations, no control of gripper orientation in the planner, no resets, and a 500 s stall clock that runs while it thinks.

## The first run

Submit with `~/.local/share/uv/tools/skypilot/bin/python scripts/submit-practice.py`, the SkyPilot tool's own Python. It ships committed code only, tries five US regions for an L4, waits for the job and copies results into `results/`.

1. **Planner and scene check, no model spend.** Both arms make planned 1 cm moves up, in x and in y. The job stops if any of these fail:
   - a move is off by more than 3 mm, is not level, or the two level moves are not at right angles;
   - scene geometry or depth is missing;
   - the modelled gripper link is more than 10 mm from Isaac's, or an arm's heading is off by more than 10 degrees;
   - an arm does not appear in the overhead image where the camera model puts it, or depth there is more than 10 cm from the arm;
   - the largest surface seen in depth is not level to within 3 degrees.
2. **Practice trial.** A fresh, sandboxed rho-agent session reads `TASK.md` and attempts the fold.

| Limit | Value |
|---|---|
| Model spend | $8 |
| Session time | 60 minutes |
| Model calls | 200 |
| Robot actions | 3,000 |
| Stall | Episode ends after 500 s without a submission |

The agent is told these limits and can read the time left from each observation. The action budget is five times the policy's 600-step cap because an agent spends steps probing. LeHome resets its environment after 5,400 steps, so the budget must stay below that. The log records the step of first success, so a result can still be read against 600.

This run is a shakedown. One trial cannot estimate a success rate. It shows whether the chain works end to end, how the agent uses the client, what it costs, and what it saves in `work/`.

## First run result

2026-11-29, `Top_Long_Seen_0`, seed 0, code at `9c9d7c1`. Results are in `results/laundry-practice-job-2/`.

| | |
|---|---|
| Outcome | No fold. None of the three "close together" conditions was ever met |
| Ending | The agent stopped itself at step 2,874 of 3,000 after the simulator went unstable |
| Agent | 20 action chunks of 42 to 237 rows, about 14 minutes, $0.90 |
| Planner and scene check | Passed: gripper link within 0.1 mm of Isaac, 1 cm moves within 0.5 mm, table level at z = 0.52 m |

What happened:

- The agent built its own tooling on the client: oriented IK, smoothed world-frame paths, a motion log and numbered photos.
- It got one sleeve folded inward with a scooping grasp under a folded edge. The other cuff kept slipping, and the first sleeve partly reopened later.
- Flat pinches at the sensed cloth surface did not grasp. Jaw angle and a 3 cm lift were not reliable evidence of a grasp.
- During the hem carry, a low and nearly horizontal reach made the simulator numerically unstable. Measured joints came back at 10^7 to 10^9 radians and the garment vanished from view.
- It saved 68 files in `work/`, including `NOTES.md` with these lessons.

Found on the way: the arm model's base sits 42 mm from the simulator's articulation root, the same for both arms. The first launch's planner check caught it before any model spend. The offset is now applied in `scripts/sim-observer.py`.

To address before the next trial:

- **Instability.** The bridge passes non-physical joint readings straight through and keeps the episode going. Detect them and end the episode with a clear reason. Find out whether the cause is the reach itself or a commanded jump.
- **Grasping** is the bottleneck, not perception or planning.
- **Budget.** The run used 96% of its actions and 11% of its model spend, so actions are the binding limit.

## Open decisions

- **Head-to-head budget.** Choose and freeze the action budget for comparison against the policy.
- **Wrist cameras.** They refresh every third step. Confirm the timing before treating a wrist frame as evidence of a grasp.
- **Garment types.** The first trial uses a long-sleeved top. Policies handled all four types unannounced, so name the types tested in any comparison.

## Comparing against the reference

Use Ilia's published numbers first. His evaluation mixed seen and unseen garments, so 74.5% is a reference for the class and the splits differ. Run his released checkpoint only for a head-to-head on our garments. [Results](https://ilialarchenko.com/projects/lehome2026/#results) · [Notes](references/ilia-larchenko-lehome.md) · [Checkpoint](https://huggingface.co/IliaLarchenko/lehome_sim)

For a claim of matching the policy, evaluate both controllers on the same garments, initial states, action budget and success criterion. Report successes out of attempts with uncertainty, and count infrastructure failures separately.

## The carry-forward experiment

Let rho-agent save what it finds useful across practice trials. Freeze those files, then compare fresh sessions with and without them on identical held-out starts. [Research idea](laundry-agent-ideas.md)

- Pair garment, initial pose, action budget and scorer across conditions.
- Keep the model, prompts, client and limits fixed.
- Use a fresh simulator process per seed and verify the reset record for each pair.
- Give each trial its own copy of the frozen files.
- Record folds, steps, simulated and wall time, model calls and cost.
- For a reported run, cross-check the bridge's recorded `success` against the simulator's own log.
