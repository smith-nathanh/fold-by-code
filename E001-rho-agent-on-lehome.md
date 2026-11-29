# E001: rho-agent folding a garment in LeHome

Can rho-agent, working as a coding agent in a terminal, fold a garment in the LeHome simulator? A second question follows: do files the agent saves during practice help a fresh session fold an unfamiliar garment?

This replaces the earlier `HANDOFF.md`. Commands and implementation details are in the [README](README.md). The agent's own instructions are in [TASK.md](TASK.md). Wait for Nathan's go-ahead before launching cloud jobs.

| | |
|---|---|
| Status | Harness built and tested on CPU. No agent trial has run yet |
| Controller | rho-agent (pinned `d8c4176`) with `gpt-6.2-sol`, medium reasoning, `bash` and `view_image` |
| Simulator | LeHome at `5ea947e`, Isaac Sim, two SO-101 arms, three RGB cameras |
| Reference | Ilia Larchenko's policy: 74.5% on long-sleeved tops, 79.63% overall |
| First run | One gated practice trial on `Top_Long_Seen_0`, seed 0 |

## Design: a coding agent with an EFE-style client

The agent writes and runs Python against a robot client. The simulator is paused whenever the agent holds an observation, and one call can run a long, smooth motion. The agent is expected to build its own motion and checking functions.

Three designs were considered on 2026-11-28.

| Design | Decision | Why |
|---|---|---|
| Inspect Robots standard agent: fixed tools such as `move_to`, one motion per model turn | Rejected | On RoboDojo-RC Tier 1 the same model scored 65.7% this way and 97.3% in a coding harness. Its policies also reset every trial, which blocks carrying files forward. Its Isaac adapter is single-arm |
| Coding harness, as in Robocurve's Codex run | Adopted | Fable 5.2 and Gemini 4 Neon showed the same gain from coding harnesses. Robocurve attributes most of it to the model writing its own tools and sending several moves per turn |
| EFE's full harness (Harbor, three containers per task) | Client copied, infrastructure not | EFE is the same style, with a public, documented client that rho-agent already succeeded on in E011. Porting LeHome into EFE's task packaging would add work without helping the question |

Sources: [Robocurve's comparison](https://robocurve.org/blog/codex-vs-inspect-robots/) · [Inspect Robots](https://github.com/robocurve/inspect-robots) · [EFE protocol](https://github.com/mll-lab-nu/embodied-first-exam) · [E011 report](https://github.com/smith-nathanh/rho-agent/blob/fa1d388/experiments/E011-efe-cpu-standard-sol/README.md)

In E011's battery-swap success the agent calibrated with forward kinematics, wrote its own IK and smooth interpolation, and sent about 60 chunks of 50 to 330 rows. It used 98 model calls, 18.7 minutes and $0.84.

## How the pieces connect

LeHome's evaluator asks a remote policy server for an action at every step. The bridge (`laundry_robot/bridge.py`) is that server. It holds each request until the agent submits targets, so LeHome keeps its own reset, physics and success check. The agent reaches only the actor endpoints. The simulator uses a private per-episode URL, and the evaluator's check values are logged but never sent to the agent.

## What the agent's client offers

Modelled on EFE's `rcb_client`. The right-hand column is what EFE has and this client still lacks.

| Area | `laundry_robot.Robot` | Still missing |
|---|---|---|
| Self-description | `spec()`: action budget, longest chunk, joint order and limits, units, frames | Gripper range, control rate, simulated time per step |
| Observation | Joints, three RGB frames, modelled gripper positions, steps left, stall and session time left | Joint velocities, measured gripper pose, depth |
| Kinematics | `fk`, `ik_to` (absolute position), `ik` (relative), both position-only | Orientation targets |
| Motion | `submit` up to 300 rows; `joint_path` and `cartesian_path` build eased rows for one or both arms | |
| Cameras | Named, uncalibrated | Intrinsics and extrinsics |
| Practice | One episode per session | Resets within a session |

The missing items need changes inside the simulator process and a GPU machine to test, so they follow the first run.

## The first run

One queued job, submitted with `uv run python scripts/submit-practice.py` from this directory. It reads the OpenAI key from `~/proj/rho-agent/.env`, ships committed code only, tries five US regions for an L4, waits for the job and copies results into `results/`.

1. **Planner check, no model spend.** Both arms make planned 1 cm moves up, in x and in y. The job stops if Isaac's measured gripper motion disagrees by more than 3 mm, is not level, or the two level moves are not at right angles.
2. **Practice trial.** A fresh, sandboxed rho-agent session reads `TASK.md` and attempts the fold.

| Limit | Value |
|---|---|
| Model spend | $10 |
| Session time | 60 minutes |
| Model calls | 200 |
| Robot actions | 3,000 |
| Stall | Episode ends after 500 s without a submission |

The agent is told all of these and can read the time left from each observation.

The action budget is five times the 600-step cap of the released evaluation script, because an agent spends steps probing and checking that a trained policy does not. LeHome's environment resets itself after 5,400 steps (`episode_length_s = 60` at 1/90 s per step), so the budget must stay below that. At up to 0.35 s of wall time per step, 3,000 steps can take 17 minutes of the session. Record the step of first success so the result can still be read against the 600-step cap.

## What this run can show

It is a shakedown. One trial cannot estimate a success rate. It shows whether the chain works end to end, how the agent uses the client, what it costs, and what it chooses to save in `work/`. A completed fold on the first attempt would be a surprise.

## Open decisions

- **Head-to-head budget.** Practice uses 3,000 actions. The budget for held-out comparison against the policy is still to be chosen and frozen.
- **Fold description.** LeHome's checker confirms the structure: six points, three pairs close, two pairs apart. This fork re-checks every 30 steps (`LEHOME_CHECK_INTERVAL`). Which points are cuffs, shoulders or hem is undocumented. "Sleeves in, then fold in half lengthwise" in `TASK.md` is an inference from the starting distances.
- **Depth.** The competition supplied overhead depth and Ilia's policy did not use it. It is switched off here.
- **Scene layout.** LeHome's config gives the arm mounting positions, the top camera's pose and lens, and 640x480 images. Putting these in `spec()` would give the agent one shared frame for both arms and a calibrated overhead view. It needs a check in Isaac first.

## Comparing against the reference

Use Ilia's published numbers first. His evaluation mixed seen and unseen garments, so 74.5% is a reference for the class and the splits still differ. Run his released checkpoint only for a head-to-head on our garments. [Results](https://ilialarchenko.com/projects/lehome2026/#results) · [Notes on his policy](references/ilia-larchenko-lehome.md) · [Checkpoint](https://huggingface.co/IliaLarchenko/lehome_sim)

For any claim of matching the policy, evaluate both controllers on the same garment IDs, initial states, action budget and success criterion. Report successes out of attempts with uncertainty, and count infrastructure failures separately.

## The carry-forward experiment

Let rho-agent save whatever it finds useful across practice trials. Freeze those files, then compare fresh sessions with and without them on identical held-out starts. [Research idea](laundry-agent-ideas.md)

- Pair garment ID, release, initial pose, augmentation, action budget and scorer across conditions.
- Keep the model, prompts, client and limits fixed across the two rho-agent conditions.
- Use a fresh simulator process for each seed and verify the reset record for each pair.
- Give each trial its own copy of the frozen files so writes do not carry over.
- Record completed folds, executed steps, simulated and wall time, model calls and cost.
- Choose and freeze the action budget before the held-out runs.
- For a reported run, verify from the actor's own account that the evaluator logs, the private URL and the simulator process are out of reach.
