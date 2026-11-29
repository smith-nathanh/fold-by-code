# E002: practice with resets and grasp feedback

[E001](E001-rho-agent-on-lehome.md) ran one practice trial and did not fold the top. E002 asks whether the same agent folds it once the three things that held it back are addressed: no usable sign of a grasp, one attempt per session, and no control of which way the gripper points.

The design, the fold descriptions and what to disclose are unchanged from E001. The agent's instructions are in [TASK.md](TASK.md). Wait for Nathan's go-ahead before launching cloud jobs.

| | |
|---|---|
| Status | Ran in Isaac on 2026-11-29. No fold, but closer than E001. See [Result](#result) |
| Controller | rho-agent (pinned `d8c4176`) with `gpt-6.2-sol`, medium reasoning, as in E001 |
| Run | One practice session on `Top_Long_Seen_0`, seed 0, with up to four episodes |

## What changed from E001

| Problem in E001 | Change |
|---|---|
| A failed grasp left the garment worse, and the agent had to carry on from there | `r.reset()` starts another episode from the same start. A session has four episodes of 1,500 actions |
| No trustworthy sign of a grasp | Each observation carries the torque every motor is applying, with the two grippers picked out as `gripper_load` |
| The planner fixed position only, so the agent wrote its own oriented planner | `ik_to` and `cartesian_path` take `tilt` (angle from straight down) and `roll` (wrist roll). The arm has five joints, so these two are all that is left after position |
| Wrist images could not be related to the scene | Each observation carries both wrist cameras' poses; `r.wrist_pixel` projects a world point into a wrist image |
| The agent worked out the table height itself | `r.table_height(obs)` reads it from depth |
| The simulator went unstable and the episode carried on with joint readings of 10^7 radians | The bridge ends the episode at the first reading beyond 4 rad, with reason `simulator_unstable`, and plays no more of the chunk |
| The log could not show what the joints did | Every step's measured joints and motor torques are logged |

Still not provided: joint velocities, and a measured gripper pose. The model matches Isaac to 0.1 mm, so the second is not needed.

## What E001's instability was not

The targets the agent submitted are in E001's log. The final chunk moved at most 0.028 rad per step and stayed inside every joint limit, so the blow-up was not a commanded jump. Both wrist rolls were within a degree of their limits and the left arm was making a large reach close to the table. The cause is still unknown. E002's log will hold the joint and torque readings leading up to any repeat.

## Checked before any model spend

The planner and scene check from E001 runs first and now also stops the job if:

- motor torque is missing or not finite;
- a wrist camera's pose or lens is missing, or the camera is reported more than 20 cm from its gripper;
- the gripper points more than 2 degrees from where the model has it;
- a reset does not start a second episode, the arms restart elsewhere, or the garment's start pose differs between the two episodes.

It also reports how much of the depth image changed between the two starts. That figure is recorded, not enforced, because cloth may settle a little differently each time.

## Still unverified

- **Recovery.** Whether a reset restores a simulator that has gone unstable. It did not go unstable in this run.
- **Wrist camera orientation.** The camera's position matches its mount. Nothing has checked that a projected point lands where it appears in the image.

## Result

2026-11-29, `Top_Long_Seen_0`, seed 0, code at `a083a45`. Results are in `results/laundry-practice-20261129T1256Z-job-2/`.

| | |
|---|---|
| Outcome | No fold in any of four episodes |
| Best | Episode 2 met one of the scorer's three "close together" conditions, a hem corner at its shoulder. E001 met none |
| Actions | 5,948 of 6,000, in 54 chunks. The agent reset three times; the last episode ran out of actions |
| Agent | About 31 minutes, $1.49 |
| Instability | None |

Closest each scored distance came to zero, in the scorer's units. Sleeve ends started at 5.23 and the hem corners at 3.47 and 3.80:

| Episode | Sleeve ends | Hem corner, one side | Hem corner, other side |
|---|---|---|---|
| E001 | about 3.8 | 3.47 | 3.80 |
| 0 | 4.92 | 3.47 | 3.64 |
| 1 | 2.99 | 3.44 | 3.57 |
| 2 | 4.98 | 2.64 | 0.54 |
| 3 | 1.12 | 1.04 | 2.73 |

What the changes did:

- **Resets worked and were used.** The agent improved from one episode to the next and by episode 3 folded both sleeves inward and released them by step 620.
- **Tilt and roll were used** in eight of its scripts. It did not write its own planner this time.
- **Motor load did not help.** The agent's notes say gripper gap and load "showed no difference from empty close". It judged grasps from the overhead and wrist images.
- **`wrist_pixel` and `table_height` went unused.**
- **The hem is now the obstacle.** It could carry one hem corner to the shoulders but not both, and suspects it picked up a single layer or lost the edge mid-carry.

The agent found a grasp that held: lower until the table stops the jaw tip, stop pressing, then close with the fixed finger outside a seam. It saved a replay of the sleeve fold for this exact start, which will not transfer to another layout.

Found on the way, by the pre-spend check and before any model spend:

- LeHome draws each reset's garment layout from one running random stream, so the same seed does not repeat the start. The observer now rewinds that stream for later episodes.
- Isaac's pose reading for the wrist cameras does not follow the arm. The observer now places each camera from the gripper link it is mounted on.
- The first launch found no L4 in any of five US regions. Six Canadian and European regions were added.

## Limits

| Limit | E001 | E002 |
|---|---|---|
| Robot actions | 3,000 in one episode | 1,500 in each of 4 episodes |
| Session time | 60 minutes | 90 minutes |
| Model calls | 200 | 300 |
| Model spend | $8 | $8 |
| Stall | 500 s | 500 s, also between episodes |

The episode length and count are a first guess. Shorter episodes favour starting again over repairing a bad state. A scored trial would still be one episode, read against 600 steps.

Expected cost is a few dollars of model spend and up to about $2.50 of VM time, which is two hours at the L4 rate including setup. Both are estimates.

## Open decisions

- **Astra.** After this run, one paired session with GPT-6.2 Astra on the same garment and seed would show what the model adds. It costs roughly ten times Sol per token, so the spend cap would need raising. The model id and price are not yet confirmed.
- **Reasoning effort.** Sol ran at medium. High is a cheaper change to try than Astra.
- **Carry-forward.** This session's `work/` holds a sleeve sequence that worked and specific hem pickup points. Giving a fresh session those files on the same start is now a direct test of the second question.
- **Actions.** Every episode used nearly all of its 1,500 actions, and the sleeves alone took 620. The hem needs more room, or the sleeve replay to save it.
- **Motor load.** It gave no signal on thin cloth. Decide whether to drop it from the brief.
