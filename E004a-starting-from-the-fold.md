# E004a: starting from the files of the session that folded

[E004](E004-grasp-hint.md) ended with the agent's first fold and a `work/` folder holding the joint commands, a replay script and notes. E004a repeats that session with one change: the new agent starts with that folder.

Does a fresh session that starts with those files fold the shorts again, and how quickly?

Everything else is as in E004: the same garment, seed and start, the same brief with the grasp hint, model and limits. Wait for Nathan's go-ahead before launching cloud jobs.

| | |
|---|---|
| Status | Launched on 2026-11-30. No result yet |
| Controller | rho-agent (pinned `d8c4176`) with `gpt-6.2-sol`, medium reasoning |
| Run | One practice session on `Pant_Short_Seen_0`, seed 0, four episodes of 1,500 actions |
| Starts with | `results/laundry-practice-20261130T2152Z-job-4/practice-20261130T215346Z/work/`, 180 files |

## What the agent inherits

| File | What it is |
|---|---|
| `NOTES.md` | What worked and failed, the grasp that held, and how to reproduce the fold |
| `run_shorts_fold.py`, `shorts_fold.npy` | A script that replays the joint commands of the successful episode |
| `common.py`, `fastik.py`, `grip.py`, `fold_arc.py` and others | Tooling the E004 agent built on the client |
| `actions_*.npy`, pictures | Every chunk it sent and its camera checkpoints |

The agent is told in its first message that `work/` holds an earlier session's files and to read them before acting.

## What this can and cannot show

- **It can show** whether the saved fold repeats. The start is identical, so replaying the recording may be enough. In [E003](E003-shorts.md) a replayed sequence missed after a reset, because pushed cloth did not move the same way twice.
- **It can show** what the agent does if the replay misses: whether the notes and tooling let it recover faster than E004's three episodes.
- **It cannot show** that the files help on a different start or garment. That needs a start where only the notes and tooling apply.
- **One session is one sample.** E004 itself is the only comparison.

| Outcome | Meaning |
|---|---|
| Folds in the first episode | The saved files carry the fold over on an identical start |
| Folds later, or only after changes | The recording alone is not repeatable; the notes and tooling did the work |
| No fold | The E004 fold was fragile. Repeat E004 before building on it |

## Running it

```bash
~/.local/share/uv/tools/skypilot/bin/python scripts/submit-practice.py --garment Pant_Short_Seen_0 --kind pant_short --prior-work results/laundry-practice-20261130T2152Z-job-4/practice-20261130T215346Z/work
```

Expected cost is as for E004: about $2 of model spend, capped at $8, and about $1 of VM time. Both are estimates.
