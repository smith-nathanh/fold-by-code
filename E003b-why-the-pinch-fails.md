# E003b: why the agent's pinch fails

[E003a](E003a-replaying-demonstrations.md) showed the simulator grasps cloth when the demonstrations are replayed, so the agent's failures come from how it grasps. E003b finds which difference matters.

Why does a pinch hold for the demonstrations and not for the agent?

This is a diagnosis, not an agent run. Claude drove a live simulator session by hand on 2026-11-30, with scripted motions and the scorer's readings. Nothing here counts as the agent folding anything.

| | |
|---|---|
| Status | Done on 2026-11-30. The cause is found for both grippers, and a scripted fold from the agent's start now succeeds. See [Result](#result) |
| Controller | None. Scripted motions sent through the bridge over an SSH tunnel |
| Run | 43 episodes on `Pant_Short_Seen_0` in two sessions, about 90 minutes of VM time |
| Model spend | None |

## Result

**A pinch that comes straight down onto flat cloth picks up nothing. A pinch that lands on the bare table beside the cloth and slides a finger under the edge before closing does hold.**

The demonstrations slide. In demonstration 0 the left gripper lands at table height about 4 cm outside the garment, slides 5 cm along the table with the jaw open, and only then closes. The right gripper slides about 2 cm. The agent in [E003](E003-shorts.md) came straight down on top of the cloth and closed.

The direct test used the agent's garment start from E003 and one scripted pinch, run both ways with everything else equal:

| Pinch | Runs | Waistband side carried over |
|---|---|---|
| Land beside the edge, slide 7 cm under, close, lift, carry | 5 | 5 |
| Come straight down at the same closing point, close, lift, carry | 1 | 0 |

With the slide, the scorer's waistband distance fell from 1.71 to between 0.60 and 0.66 and its condition was met every time. Straight down, it stayed at 1.69.

### The leg-hem side

In the first session the scripted slide never picked up the leg-hem corner. A second session the same day found why, by tabulating the landing and closing of both grippers in all 25 demonstrations and copying the right gripper's numbers.

The demonstrations' right gripper does not land flat and then slide. It arrives leaning about 0.3 rad and is still descending as it moves 2 to 5 cm under the hem. Its jaw is a little wider than the left one, about 0.5 rad.

All runs below start from the agent's garment pose in E003, with the left gripper doing the slide from the table above.

| Right gripper | Runs | Leg hem carried | Scorer says folded |
|---|---|---|---|
| Lean in and descend while moving under the hem | 4 | 4 | 4 |
| Lean in, but land flat first | 1 | 1 | 1 |
| Descend while moving under, but upright | 1 | 1 | 1 |
| Upright and landing flat first, same place | 1 | 0 | 0 |
| Lean and descend, 2.5 cm further onto the cloth | 1 | Part way: leg distance 1.62 to 1.00 | 0 |

So on this side the gripper has to come in under the hem at an angle, by leaning or by descending as it moves. Either one was enough in a single run each. Upright and flat, it pushed the hem away: the leg distance grew from 1.62 to 2.02.

These six folds are scripted by Claude with the scorer's readings in view. They show the fold is reachable with our client from the agent's start. They are not the agent folding.

### A second start

The same recipe was run from demonstration 3's start, which is 5 cm to one side and turned about 10 degrees.

| Aim | Result |
|---|---|
| The E003 grasp points moved by the garment's shift only | Waistband carried, leg hem part way. Not folded |
| Right gripper aimed where demonstration 3 itself grasped, 1.6 cm away | Folded |

The recipe carries over when the gripper is aimed at where the hem is. Fixed offsets from the garment's centre are not accurate enough, because the garment is also turned. A third start, demonstration 0's, was not run: the shifted path was out of the arm's reach.

## What was ruled out

Each row changes one thing and leaves the rest alone.

| Test | Result |
|---|---|
| Demonstration 0 replayed raw | Folds |
| Demonstration 0 rebuilt through our planner | Folds |
| Same, jaw opened to 0.75 rad | Folds |
| Same, three times slower | Folds |
| Same, grasp points 2 cm further in | Folds |
| Same, grasp points 2 cm sideways toward the corners | One gripper comes up empty |
| Same, 4 cm sideways | Both come up empty |
| The agent's first pinch from E003, replayed | Lifts nothing |
| The agent's pinch moved 1.5, 3 and 4.5 cm in from the edge | Lifts nothing, all three |
| The agent's pinch lowered 4, 8 and 12 mm, at three positions | Lifts nothing, all six |

So the planner, the jaw opening and the speed are not the cause. Moving the agent's straight-down pinch around or pressing it lower does not rescue it: twelve straight-down pinches lifted nothing.

The sideways shifts fit the same explanation. Shifted 2 cm outward, the demonstration's slide ends at the cloth's edge instead of under it.

## What is still open

- **One garment, two starts.** Everything ran on one pair of shorts, from the agent's E003 start and one other.
- **Finding the hem.** The script was given grasp points by hand. An agent has to find the edge from the camera, to within about 2 cm.
- **Small counts.** The leg-hem comparisons are one run per variant, apart from the four repeats of the full recipe.
- **The long-sleeved top.** Its hem failures in E002 and E002a look alike, and were not tested here.

## What this means for the agent

The agent's two partial successes in E003 were a hook into the waistband opening and a level scoop under a leg hem. Both get a finger under the cloth. Its pinches from above never did.

The agent was not told how to grasp. One sentence would carry this finding: a gripper closing on top of flat cloth holds nothing, so come in from the bare table beside an edge, low and at an angle, and get a finger under before closing. That says nothing about the scorer. Whether to tell it, or to give it a grasp tool that does this, is a design choice for the next experiment.

## Files

Scripts and pictures are in `results/live-diagnosis-20261130/`, which git ignores.

| File | What it is |
|---|---|
| `dbg.py` | Helpers for driving the session |
| `c_vary.py`, `c4.py` | The demonstration with one thing changed |
| `b_agent.py`, `b2.py`, `b3.py` | The agent's pinch, moved and lowered |
| `slide.py`, `slide2.py` | The pinch with and without the slide |
| `demo_slides.py` | Landing, slide and closing of both grippers in all 25 demonstrations |
| `slide3.py`, `slide4.py`, `slide5.py` | The leg-hem tests and the second start |
| `slide-carried.png`, `straight-down-carried.png` | The same moment in the two runs |

## Running it

```bash
~/.local/share/uv/tools/skypilot/bin/python scripts/submit-practice.py --debug-session --garment Pant_Short_Seen_0 --kind pant_short
ssh -N -L 8765:127.0.0.1:8765 laundry-practice
```

The first command starts the simulator and bridge on a VM and waits. The second opens the tunnel, after which the scripts talk to `http://127.0.0.1:8765`. The session ends after an hour without a command.
