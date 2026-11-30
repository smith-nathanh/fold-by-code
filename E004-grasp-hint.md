# E004: a grasp hint

Four agent sessions never got a grasp to hold through a carry. [E003b](E003b-why-the-pinch-fails.md) found why: the agent closes its gripper on top of flat cloth, and the demonstrations get a finger under the edge first. E004 tells the agent that and changes nothing else.

Can the agent fold the shorts once it is told how to grasp?

Wait for Nathan's go-ahead before launching cloud jobs.

| | |
|---|---|
| Status | Launched on 2026-11-30. No result yet |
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

## Running it

```bash
~/.local/share/uv/tools/skypilot/bin/python scripts/submit-practice.py --garment Pant_Short_Seen_0 --kind pant_short
```

Expected cost is as for E003: about $2 of model spend, capped at $8, and $1 to $2.50 of VM time. Both are estimates.
