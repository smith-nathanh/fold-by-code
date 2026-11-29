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
| Self-description | `spec()`: action budget, longest chunk, joint order and limits, units, frames, scene geometry | Control rate, simulated time per step |
| Observation | Joints, three RGB frames, overhead depth, modelled gripper positions, steps left, stall and session time left | Joint velocities, measured gripper pose |
| Kinematics | `fk`, `ik_to` (absolute position), `ik` (relative), both position-only | Orientation targets |
| Motion | `submit` up to 300 rows; `joint_path` and `cartesian_path` build eased rows for one or both arms | |
| Cameras | Overhead camera calibrated in a shared world frame: `locate`, `pixel`, `cloud`, `to_base`, `to_world` | Wrist camera calibration |
| Practice | One episode per session | Resets within a session |

The scene geometry is read from the simulator at the start of each episode: both arm base poses, the overhead camera's pose and lens, and joint names and limits. The arms and cameras are defined once for the whole environment and do not change between garments. In a plain evaluation run only the garment varies: which one, a few centimetres of position, and up to about 25 degrees of tilt before it is dropped. LeHome's visual and geometric augmentation is off unless `LEHOME_GARMENT_AUGMENTATION=1` is set, which this harness does not do.

Depth and scene geometry reach the bridge through `scripts/sim-observer.py`, which wraps LeHome's evaluator. LeHome's own remote policy drops depth. None of this has run in Isaac yet; the planner check below is its first test.

## The first run

One queued job, submitted with `uv run python scripts/submit-practice.py` from this directory. It reads the OpenAI key from `~/proj/rho-agent/.env`, ships committed code only, tries five US regions for an L4, waits for the job and copies results into `results/`.

1. **Planner check, no model spend.** Both arms make planned 1 cm moves up, in x and in y. The job stops if Isaac's measured gripper motion disagrees by more than 3 mm, is not level, or the two level moves are not at right angles. It also stops if the scene geometry or depth is missing, if the modelled gripper position is more than 10 mm from Isaac's, or if the largest surface seen in depth is not level to within 3 degrees.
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
- **Wrist cameras.** They refresh every third step and have no calibration. Confirm the refresh timing before treating a wrist frame as evidence of a grasp.

## What the agent is told about the fold

LeHome told entrants only "fold the garment on the table". Trained policies learned the target from demonstrations. The agent has none, so [TASK.md](TASK.md) describes the fold for each of the four garment types in words and leaves the agent to identify the type from the cameras, as the policies had to.

The descriptions come from public material, researched on 2026-11-28:

- **The rule:** LeHome's success checker compares six marked points per garment. Its source is public.
- **The landmarks:** the six points were plotted on the public garment meshes, two garments per type. For tops they are the shoulders, sleeve ends and bottom-hem corners. For trousers they are waist corners, knees and ankles. For shorts they are waist corners and leg hems.
- **The sequence:** one or two released demonstration episodes per type, which agree with the stage comments in Ilia's code.

| Garment | Rule in words |
|---|---|
| Tops | Sleeve ends meet. Each hem corner meets the same-side shoulder. Shoulders stay apart and hem corners stay apart |
| Long trousers | Each ankle meets the same-side waist corner. The waist stays away from the knees |
| Shorts | Waist corners meet and leg hems meet. The waist stays away from the leg hems |

Kept out of the brief, because an entrant's policy could not see them at run time: the point indices, numeric thresholds, live check distances, and the garment's name and type. The bridge logs the check values and never sends them to the agent.

Released demonstrations average 163 to 332 steps depending on garment type. Success is latched at the first passing check, which this fork runs every 30 steps (`LEHOME_CHECK_INTERVAL`). There is no hold, release or stillness requirement.

The first trial uses a long-sleeved top. A challenge policy handled all four types unannounced, so say which types were tested when comparing against the 74.5%.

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
