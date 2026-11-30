# E004a: starting from the files of the session that folded

[E004](E004-grasp-hint.md) ended with the agent's first fold and a `work/` folder holding the joint commands, a replay script and notes. E004a repeats that session with one change: the new agent starts with that folder.

Does a fresh session that starts with those files fold the shorts again, and how quickly?

Everything else is as in E004: the same garment, seed and start, the same brief with the grasp hint, model and limits. Wait for Nathan's go-ahead before launching cloud jobs.

| | |
|---|---|
| Status | Ran on 2026-11-30. Folded in the first episode by replaying the saved commands. See [Result](#result) |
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

## Result

2026-11-30, code at `67669c9`. Results are in `results/laundry-practice-20261130T2225Z-job-5/practice-20261130T222717Z/`.

| | E004 | E004a |
|---|---|---|
| Fold | In episode 2 | In episode 0 |
| Actions to the fold | 3,846 over three episodes | 869 |
| Agent | About 23 minutes, $1.59 | About 3 minutes, $0.07 |
| Episodes used | 3 of 4 | 1 of 4 |

The agent read the notes, ran the saved replay script, and the scorer ended the episode with `success` at step 869, the same step as in E004. It then stopped, leaving three episodes unused. The closest distances were 0.90 for the waistband corners and 0.19 for the leg hems.

- **The saved files carried the fold over** on an identical start, at about a twentieth of the cost.
- **The recording repeated exactly this once.** Unlike the E003 sequence that missed after a reset, this one landed at the same step. One replay does not say how often it would.
- **Nothing here tests a different start.** The agent replayed joint commands, so its notes and tooling were not exercised. As in E004, the scorer accepted the fold while the grippers still held the cloth.

## Running it

```bash
~/.local/share/uv/tools/skypilot/bin/python scripts/submit-practice.py --garment Pant_Short_Seen_0 --kind pant_short --prior-work results/laundry-practice-20261130T2152Z-job-4/practice-20261130T215346Z/work
```

Expected cost is as for E004: about $2 of model spend, capped at $8, and about $1 of VM time. Both are estimates.
