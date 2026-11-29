# E002: practice with resets and grasp feedback

[E001](E001-rho-agent-on-lehome.md) ran one practice trial and did not fold the top. E002 asks whether the same agent folds it once the three things that held it back are addressed: no usable sign of a grasp, one attempt per session, and no control of which way the gripper points.

The design, the fold descriptions and what to disclose are unchanged from E001. The agent's instructions are in [TASK.md](TASK.md). Wait for Nathan's go-ahead before launching cloud jobs.

| | |
|---|---|
| Status | Built and tested against a simulated simulator on 2026-11-29. Not yet run in Isaac |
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

## Not yet verified in Isaac

Everything above passes against a stand-in simulator. These depend on Isaac and are what the pre-spend check is for:

- **Motor torque.** The observer reads `applied_torque` from each arm. Whether it tells a grasp of thin cloth from a close on nothing is the open question this run tests.
- **Wrist camera poses.** Read from the camera sensors each step.
- **Resets.** LeHome's loop supports a second episode in the same process. Whether the same seed gives the same start has not been observed.
- **Recovery.** Whether a reset restores a simulator that has gone unstable.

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
- **Carry-forward.** E001's `NOTES.md` exists and could seed this session. This run starts fresh so the changes above are the only difference.
