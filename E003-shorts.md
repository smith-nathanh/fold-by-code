# E003: a simpler garment

Three sessions on a long-sleeved top ([E001](E001-rho-agent-on-lehome.md), [E002](E002-practice-with-resets-and-grasp-feedback.md), [E002a](E002a-starting-from-saved-files.md)) produced no fold. The last two stalled at the same place: carrying the hem up to the shoulders. E003 changes only the garment, to shorts.

Can this setup fold anything? Shorts need one fold where the top needs three.

Everything else is as in E002: the same client, brief, model and limits, and no inherited files. Wait for Nathan's go-ahead before launching cloud jobs.

| | |
|---|---|
| Status | Designed on 2026-11-29. Not yet run |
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

Not yet verified: that `Pant_Short_Seen_0` exists in the downloaded assets. The name follows LeHome's documented pattern and its type folder `Pant_Short`; the garment files themselves are not in the public repository. The planner check will settle it.

## Running it

```bash
~/.local/share/uv/tools/skypilot/bin/python scripts/submit-practice.py --garment Pant_Short_Seen_0 --kind pant_short
```

Expected cost is as for E002: about $1.50 of model spend and $1 to $2.50 of VM time. Both are estimates. The VM was torn down after E002a, so this launch includes the install of about 9 minutes.

## Astra, for a later run

GPT-6.2 Astra (`gpt-6.2-astra`) lists at $8 input, $0.40 cached input and $40 output per million tokens, four times Sol on each. Third-party pricing sites agree on these figures; OpenAI's own page was not checked. E002a's token counts at those rates come to about $7.26, so an Astra session needs the $8 spend cap raised to about $15.
