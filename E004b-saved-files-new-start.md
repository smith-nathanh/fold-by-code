# E004b: the saved files on a different start

[E004a](E004a-starting-from-the-fold.md) showed a fresh session repeats the fold when it starts with E004's files and the garment starts in the same place. It did so by replaying recorded joint commands. E004b moves the garment, so the recording cannot work.

Do the notes and tooling from E004 help the agent fold the shorts from a start it has not seen?

Everything else is as in E004a: the same garment, the same brief with the grasp hint, model, limits and inherited folder. Wait for Nathan's go-ahead before launching cloud jobs.

| | |
|---|---|
| Status | Ran on 2026-12-01 UTC. No fold in four episodes. See [Result](#result) |
| Controller | rho-agent (pinned `d8c4176`) with `gpt-6.2-sol`, medium reasoning |
| Run | One practice session on `Pant_Short_Seen_0`, four episodes of 1,500 actions |
| Starts with | `results/laundry-practice-20261130T2152Z-job-4/practice-20261130T215346Z/work/`, the folder E004a used |

## The new start

The garment starts where demonstration 3 starts, in every episode.

| | x (m) | y (m) | Roll (deg) | Pitch (deg) |
|---|---|---|---|---|
| E003, E004, E004a | -0.027 | 0.031 | -4.7 | 15.2 |
| E004b | -0.076 | 0.033 | 6.5 | -9.8 |

That is about 5 cm to one side and turned about 10 degrees. It was chosen because a fold is known to be reachable there: the demonstration folds from it, and so did a scripted fold in [E003b](E003b-why-the-pinch-fails.md). In E003b, grasp points shifted by the garment's movement alone missed the leg hem, so a replay with an offset is not expected to work either.

The agent is not told the start has moved. The brief says a reset lays the garment out as at the start of the session, which is still true. The inherited notes say the replay is for "a matching fresh garment start", so the agent has what it needs to notice.

## What changed in the code

`scripts/submit-practice.py --start-pose` takes six numbers and the bridge starts every episode there. Without it the simulator draws the start from seed 0 as before.

## What this can and cannot show

- **It can show** whether the agent notices the start differs, and what it does then: replay anyway, adapt the recording, or use the notes and tools to grasp afresh.
- **It can show** whether it folds, and in how many episodes, against E004's three from nothing.
- **It cannot separate** the saved files from the start itself. This start may be easier or harder than E004's. That needs the same start without the files.
- **One session is one sample.**

| Outcome | Meaning |
|---|---|
| Folds in fewer episodes or less spend than E004 | Consistent with the notes and tooling carrying over. Run the no-files control to confirm |
| Folds, about as slowly as E004 | The files gave little beyond the recording |
| No fold | The files do not carry over to a new start as they are, or this start is harder. Run the control |

## Result

**No fold. The agent noticed the garment had moved and did not run the old recording as it was, but it needed all four episodes to get both corners lifted, and the leg hem slipped out during the fold.**

| Episode | Ended | Actions | Lowest waistband distance | Lowest leg-hem distance |
|---|---|---|---|---|
| 0 | `simulator_unstable` | 146 | 1.69 | 1.61 |
| 1 | `simulator_unstable` | 174 | 1.69 | 1.60 |
| 2 | Agent reset | 1,406 | 1.69 | 1.60 |
| 3 | Out of actions | 1,500 | 0.42, condition met | 1.60 |

The agent ran for about 20 minutes and spent $1.49. Results are in `results/laundry-practice-20261201T0151Z-job-6/practice-20261201T015312Z/`.

| | E004 (no files, old start) | E004a (files, old start) | E004b (files, new start) |
|---|---|---|---|
| Folded | Yes, episode 2 | Yes, episode 0 | No |
| Actions sent | 3,846 | 869 | 3,226 |
| Spend | $1.59 | $0.07 | $1.49 |

### What the agent did

- **It saw the start had changed.** It compared its first overhead picture with a saved one and measured the shift as about 52 mm and 3 degrees. Its notes say not to run the old replay here.
- **Its shifted replay broke the simulator.** Episode 0 ended `simulator_unstable` on the first low approach of the recording moved by that offset. Episode 1 ended the same way on a single open gripper coming down by the waistband. Neither had happened in E004 or E004a.
- **It rebuilt both grasps from its tooling.** In episode 3 it lifted the waistband at step 782 and the leg hem by step 1074, both by descending outside the edge and sliding in and down, as the hint and its earlier notes describe.
- **The leg hem slipped out during the fold, twice.** It re-grasped once and lost it again as the actions ran out. The scorer's leg-hem distance never moved.

### What this shows

- **The recording does not carry over, and the agent knew it.** That part of the saved files was no use at a start 5 cm away.
- **The notes and tooling did not make it faster.** It used about as many actions and as much money as E004 did from nothing, and did not fold. On this run the files bought the grasp method and little else.
- **It cannot say the files hurt or that this start is harder.** There is no run at this start without the files, and each cell above is one session.
- **Two early endings cost half the episodes.** Why a low approach is unstable at this start and was not at the old one is not known.

### Why the files did not carry over

A look through the 36 scripts and the notes E004 saved, after the run:

- **Everything is in table coordinates.** The scripts are thin wrappers with positions typed in. `shape_cuff.py` sweeps the right gripper from x=0.157 to 0.091 at y=0.150. The notes give the grasp as a table position, not as a distance from the hem.
- **Nothing finds the garment.** Only `depthinfo.py` reads the camera, and it draws a height picture for the agent to look at. At the new start the agent re-found every point by eye.
- **The fold is a recording.** The winning episode was 292 replayed rows, a sweep, a pinch and an arc, run without checks between stages.
- **The fold had little margin.** In E004 the scorer accepted mid-arc with both grippers still holding. Here the hem slipped during the same kind of arc.

Our setup allowed this. Every episode of every session started from one pose, the brief never said a later start could differ, and the session ended at the first success, so a recording was the cheapest thing that worked and was never tested again.

The session left its own notes for this start in `work/CURRENT_START.md`, with a recorded prefix that reaches both corners lifted.

## Running it

```bash
~/.local/share/uv/tools/skypilot/bin/python scripts/submit-practice.py --garment Pant_Short_Seen_0 --kind pant_short \
  --prior-work results/laundry-practice-20261130T2152Z-job-4/practice-20261130T215346Z/work \
  --start-pose -0.07587337493896484 0.03274563327431679 0.6700000166893005 6.500891208648682 -9.791024208068848 90.0
```
