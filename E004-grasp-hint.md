# E004: a grasp hint

Four agent sessions never got a grasp to hold through a carry. [E003b](E003b-why-the-pinch-fails.md) found why: the agent closes its gripper on top of flat cloth, and the demonstrations get a finger under the edge first. E004 tells the agent that and changes nothing else.

Can the agent fold the shorts once it is told how to grasp?

Wait for Nathan's go-ahead before launching cloud jobs.

| | |
|---|---|
| Status | Ran on 2026-11-30. The agent folded the shorts in its third episode, the first fold by the agent. See [Result](#result) |
| Controller | rho-agent (pinned `d8c4176`) with `gpt-6.2-sol`, medium reasoning |
| Run | One practice session on `Pant_Short_Seen_0`, seed 0, four episodes of 1,500 actions |
| Starts with | An empty `work/` |

## The hint

Two sentences are added to `TASK.md`, in the part about the gripper:

> A gripper that closes straight down on cloth lying flat on the table holds nothing, because both fingers end up on top of it. To pick cloth up, bring the open gripper down onto the bare table just beside an edge of the cloth, then move it under that edge, low and leaning inward, so one finger is underneath before you close.

Left out on purpose: the angles, distances and jaw opening measured in E003b, which corners to grasp, and anything about how the fold is judged.

The agent still has to find the cloth's edges from the camera, aim to about 2 cm, choose where to grasp and carry out the fold.

## What a fold would and would not show

The hint is human help. Claude found the technique in E003b by scripting motions with the scorer's readings in view, and the agent did not find it in four sessions.

- **A fold would show** that the agent can fold once told how to grasp, and that grasping technique was the missing piece.
- **It would not show** that the agent can work out how to fold cloth unaided. [E003](E003-shorts.md), with the same setup and no hint, stays the baseline for that.

The hint says nothing about the scorer. The demonstrations it comes from are the ones every competition entry trains on.

## What each outcome would say

| Outcome | Meaning |
|---|---|
| A fold | Technique was the gap. Next: repeat it, try other starts, and test whether saved files carry it to a new session |
| Cloth is picked up and carried, but no fold | The hint works for grasping. What is left is aim or the fold itself; read the replay |
| Still no grasp holds | Being told is not enough for this model. A grasp tool or a stronger model is the next test |

One session is one sample, and it cannot give a success rate.

## Result

2026-11-30, code at `2ca84cb`. Results and one replay video per episode are in `results/laundry-practice-20261130T2152Z-job-4/practice-20261130T215346Z/`.

| | |
|---|---|
| Outcome | Folded in episode 2, ended by the scorer with reason `success` at step 869 |
| Agent | About 23 minutes, $1.59. It stopped after the fold with one episode unused |
| Actions | 3,846 of 6,000 |

Closest each "close together" distance came to zero. Waistband corners start 1.72 apart and leg hems 1.64:

| Episode | Waistband corners | Leg hems | Condition met | Ended by |
|---|---|---|---|---|
| 0 | 0.59 | 1.64 | Waistband | The agent's reset |
| 1 | 1.02 | 0.24 | Leg hems | Budget |
| 2 | 0.92 | 0.26 | Both | Success |

What happened, from the agent's notes and the replay:

- **It used the hint, in its own way.** It grasped with the gripper low and leaning far forward, about 1.0 to 1.2 rad from vertical, closing sideways on the cloth's edge. Its notes say plain sideways pinches on flat cloth still failed.
- **It found a trick for the leg hem.** A low sweep from outside the hem pushed up a small ridge of cloth, and the next pinch on that ridge held.
- **It folded the other way from the demonstrations.** It took the two far corners and carried them to the near side. The demonstrations carry the near edge to the far side.
- **Each episode built on the last.** Episode 0 got the waistband over, episode 1 held both corners at once for the first time, and episode 2 replayed the first 292 steps of episode 1 and then finished with a lower carry.
- **It saved the fold.** `work/` has the joint commands, a script to replay them and notes on why each step worked.

Two things to keep in mind:

- **The scorer accepted the fold while both grippers still held the cloth**, near the end of the carry. The episode ends on success, so the release was never run. The last overhead frame shows the shorts folded in half with the grippers at the near edge.
- **This is one fold in one session from one start.** It is not a success rate.

The hint was the only change from [E003](E003-shorts.md), which had no grasp hold through a carry in four episodes. So the grasping technique was the missing piece for this model on this garment. The first launch of this run started a debug session by mistake, from a marker file left on the VM; it cost no model spend and the cause is fixed in `2ca84cb`.

## Running it

```bash
~/.local/share/uv/tools/skypilot/bin/python scripts/submit-practice.py --garment Pant_Short_Seen_0 --kind pant_short
```

Expected cost is as for E003: about $2 of model spend, capped at $8, and $1 to $2.50 of VM time. Both are estimates.
