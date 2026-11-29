# E002a: starting from the previous session's saved files

[E002](E002-practice-with-resets-and-grasp-feedback.md) got close: its last episode folded both sleeves and then ran out of actions on the hem. E002a repeats that session with one change. The new agent starts with the `work/` folder the E002 agent left behind.

Does a fresh session that starts with those files fold the top, or at least get further than the session that wrote them?

Everything else is as in E002: the same garment, seed and start, the same client, brief and limits. Wait for Nathan's go-ahead before launching cloud jobs.

| | |
|---|---|
| Status | Built on 2026-11-29. Not yet run |
| Controller | rho-agent (pinned `d8c4176`) with `gpt-6.2-sol`, medium reasoning |
| Run | One practice session on `Top_Long_Seen_0`, seed 0, four episodes of 1,500 actions |
| Starts with | `results/laundry-practice-20261129T1256Z-job-2/practice-20261129T125828Z/work/`, 145 files |

## What the agent inherits

| File | What it is | Likely to transfer |
|---|---|---|
| `README.md` | Notes for a successor: the grasp that held, hem pickup points that worked and failed, what to check | To any garment |
| `motion.py`, `fold.py`, `hem.py` and others | Tooling the E002 agent built on the client | To any garment |
| `replay_cuffs.py` and `actions/` | The exact joint commands that folded both sleeves, and every chunk it sent | To this garment in this layout only |
| Pictures | Camera snapshots at its checkpoints | For reference |

The agent is told in its first message that `work/` holds an earlier session's files and to read them before acting. A fresh session otherwise has no memory of E002.

## What this can and cannot show

- **It can show** whether an agent picks up where another stopped: replaying the sleeves in about 620 actions would leave about 880 for the hem in each episode.
- **It cannot show** that saved files help on an unfamiliar garment. The start is identical, so a recording is enough. That needs a different start, where only the notes and tooling apply, and a paired session without the files.
- **One session is one sample.** A better result here could be the files or could be chance. E002 itself is the only comparison.

## Also new: a replay to watch

The bridge now saves the overhead view every fifth step of every episode, where E001 and E002 kept only the pictures the agent chose to save. The agent never sees these files. After results are fetched, `python scripts/make-replay.py results/<run>/practice-<time>` writes one video per episode at the simulation's own speed, about 17 seconds for 1,500 steps.

## Running it

```bash
~/.local/share/uv/tools/skypilot/bin/python scripts/submit-practice.py --prior-work results/laundry-practice-20261129T1256Z-job-2/practice-20261129T125828Z/work
```

The run records a checksum of every inherited file in `prior-work.sha256`, and the final `work/` holds the inherited files plus whatever the new agent adds.

Expected cost is as for E002: about $1.50 of model spend and $1 to $2.50 of VM time. Both are estimates.
