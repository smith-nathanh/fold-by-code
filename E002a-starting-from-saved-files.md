# E002a: starting from the previous session's saved files

[E002](E002-practice-with-resets-and-grasp-feedback.md) got close: its last episode folded both sleeves and then ran out of actions on the hem. E002a repeats that session with one change. The new agent starts with the `work/` folder the E002 agent left behind.

Does a fresh session that starts with those files fold the top, or at least get further than the session that wrote them?

Everything else is as in E002: the same garment, seed and start, the same client, brief and limits. Wait for Nathan's go-ahead before launching cloud jobs.

| | |
|---|---|
| Status | Ran on 2026-11-29. No fold. The saved sleeve sequence worked every time; the hem still fails. See [Result](#result) |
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

## Result

2026-11-29, code at `2fbaad5`. Results and one replay video per episode are in `results/laundry-practice-20261129T1402Z-job-1/practice-20261129T141551Z/`.

| | E002 | E002a |
|---|---|---|
| Fold | No | No |
| "Close together" conditions met, best episode | 1 of 3 | 1 of 3 |
| Episodes with both sleeves folded | 1 of 4 | 3 of 3 tried |
| Actions spent on the sleeves | Whole episodes | 620 per episode |
| Actions | 5,948 | 5,216, in 65 chunks |
| Agent | 31 minutes, $1.49 | 28 minutes, $1.82 |

Closest each scored distance came to zero. Sleeve ends start at 5.23 and the hem corners at 3.47 and 3.80:

| Episode | Sleeve ends | Hem corner, one side | Hem corner, other side |
|---|---|---|---|
| 0 | 1.48 | 1.91 | 2.36 |
| 1 | 5.23 | 2.32 | 2.55 |
| 2 | 1.25 | 1.15 | 2.93 |
| 3 | 1.25 | 1.38 | 0.64 |

What happened:

- **The agent used what it inherited.** It read the notes and ran the saved sleeve replay from the first chunk. The replay folded both sleeves on all three attempts.
- **That bought more hem attempts, not a fold.** Three episodes had about 880 actions for the hem where E002 had one. It tried slow low carries, seam pinches and a hem-first order in episode 1.
- **The hem fails the same way.** One side travels and the other slips or lags, leaving the top rumpled. Its notes put this down to pinching one layer of thin cloth away from the seam.
- **No instability**, and motor load was again judged no use for telling a grasp.
- **The folder grew** from 145 files to 279, with a new `PRACTICE_SUMMARY.md` for the next session.

So a fresh session did pick up where the last one stopped, and the recording carried over exactly. It did not get measurably further on the part that was unsolved. The hem is a grasping problem that neither notes nor more attempts have cracked.

The replay recording worked: 1,046 overhead frames, 377 MB, built into four videos.

## Running it

```bash
~/.local/share/uv/tools/skypilot/bin/python scripts/submit-practice.py --prior-work results/laundry-practice-20261129T1256Z-job-2/practice-20261129T125828Z/work
```

The run records a checksum of every inherited file in `prior-work.sha256`, and the final `work/` holds the inherited files plus whatever the new agent adds.

Expected cost is as for E002: about $1.50 of model spend and $1 to $2.50 of VM time. Both are estimates.
