# E003: a simpler garment

Three sessions on a long-sleeved top ([E001](E001-rho-agent-on-lehome.md), [E002](E002-practice-with-resets-and-grasp-feedback.md), [E002a](E002a-starting-from-saved-files.md)) produced no fold. The last two stalled at the same place: carrying the hem up to the shoulders. E003 changes only the garment, to shorts.

Can this setup fold anything? Shorts need one fold where the top needs three.

Everything else is as in E002: the same client, brief, model and limits, and no inherited files. Wait for Nathan's go-ahead before launching cloud jobs.

| | |
|---|---|
| Status | Ran on 2026-11-29. No fold. No grasp held through a carry. See [Result](#result) |
| Controller | rho-agent (pinned `d8c4176`) with `gpt-6.2-sol`, medium reasoning |
| Run | One practice session on `Pant_Short_Seen_0`, seed 0, four episodes of 1,500 actions |
| Starts with | An empty `work/` |

## Why shorts

| | Long-sleeved top | Shorts |
|---|---|---|
| Fold | Each sleeve across the chest, then the hem up to the shoulders | In half, left to right |
| Scorer's conditions | 3 pairs close, 2 pairs apart | 2 pairs close, 2 pairs apart |
| Reference policy's success | 74.5% | 93.5% |

The scorer needs the two waistband corners to meet and the two leg hems to meet, while each waistband corner stays away from its own leg hem. `TASK.md` already describes this fold, and the agent is still not told which garment it has.

## What each outcome would say

- **A fold:** the chain works end to end, and the top is failing on its length and difficulty. The first `success` ending would also be the first check that the bridge reports one correctly.
- **No fold, with the cloth slipping from the grippers:** grasping is the problem on any garment. A stronger model is then the direct test.
- **No fold for another reason:** read the replay before deciding.

One session is one sample, and it cannot give a success rate.

## What changed in the code

The garment and its type were fixed in the job. They are now options on the submit script, and the planner check before any model spend runs on the same garment, so a wrong garment name stops the job before the agent starts.

The name `Pant_Short_Seen_0` was a guess from LeHome's naming pattern, since the garment files are not in the public repository. The planner check confirmed it when the job ran.

## Result

2026-11-29, code at `34c0682`. Results and one replay video per episode are in `results/laundry-practice-20261129T2241Z-job-1/practice-20261129T225331Z/`.

| | |
|---|---|
| Outcome | No fold in four episodes |
| Best | One of the two "close together" conditions met, in episodes 1 and 2, never both at once |
| Actions | 5,763 of 6,000, in 41 chunks |
| Agent | About 32 minutes, $2.14 |
| Garment name | `Pant_Short_Seen_0` exists; the planner check passed on it |

Closest each "close together" distance came to zero. Waistband corners start 1.72 apart and leg hems 1.64:

| Episode | Waistband corners | Leg hems | Condition met |
|---|---|---|---|
| 0 | 1.71 | 1.64 | Neither |
| 1 | 0.46 | 1.50 | Waistband |
| 2 | 1.27 | 0.75 | Leg hems |
| 3 | 0.94 | 1.28 | Neither |

What happened:

- **Pinching from above never picked up the cloth.** Episode 0 went entirely on grasp attempts at the corners, and the scored distances barely moved.
- **Two workarounds lifted cloth without a pinch.** A closed gripper hooked sideways into the waistband opening folded the waistband over in episode 1. A level scoop under a leg hem lifted it in episode 2, then slipped when carried.
- **Neither held on both sides at once**, so only half the fold ever landed.
- **The hook did not repeat after a reset.** Episode 3 replayed episode 1's commands and missed. The garment's start pose is identical in the log, so the pushes that came before the hook probably do not move cloth the same way twice.
- **No instability.** The agent again reported that motor load reads near zero whether or not cloth is held.

This is the outcome the design called "grasping is the problem on any garment". The agent cannot get a hold that survives a carry, on shorts as on the top. A stronger model is now the direct test, along with looking at how the reference policy's demonstrations grasp.

## Running it

```bash
~/.local/share/uv/tools/skypilot/bin/python scripts/submit-practice.py --garment Pant_Short_Seen_0 --kind pant_short
```

Expected cost is as for E002: about $1.50 of model spend and $1 to $2.50 of VM time. Both are estimates. The VM was torn down after E002a, so this launch includes the install of about 9 minutes.

## Astra, for a later run

GPT-6.2 Astra (`gpt-6.2-astra`) lists at $8 input, $0.40 cached input and $40 output per million tokens, four times Sol on each. Third-party pricing sites agree on these figures; OpenAI's own page was not checked. E002a's token counts at those rates come to about $7.26, so an Astra session needs the $8 spend cap raised to about $15.
