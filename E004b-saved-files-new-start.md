# E004b: the saved files on a different start

[E004a](E004a-starting-from-the-fold.md) showed a fresh session repeats the fold when it starts with E004's files and the garment starts in the same place. It did so by replaying recorded joint commands. E004b moves the garment, so the recording cannot work.

Do the notes and tooling from E004 help the agent fold the shorts from a start it has not seen?

Everything else is as in E004a: the same garment, the same brief with the grasp hint, model, limits and inherited folder. Wait for Nathan's go-ahead before launching cloud jobs.

| | |
|---|---|
| Status | Designed on 2026-11-30. Not yet run |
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

## Running it

```bash
~/.local/share/uv/tools/skypilot/bin/python scripts/submit-practice.py --garment Pant_Short_Seen_0 --kind pant_short \
  --prior-work results/laundry-practice-20261130T2152Z-job-4/practice-20261130T215346Z/work \
  --start-pose -0.07587337493896484 0.03274563327431679 0.6700000166893005 6.500891208648682 -9.791024208068848 90.0
```
