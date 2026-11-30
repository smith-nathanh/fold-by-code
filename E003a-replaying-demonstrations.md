# E003a: replaying demonstrations in our setup

Four agent sessions on two garments failed at the same point: no grasp held through a carry ([E003](E003-shorts.md)). The organizers' demonstrations fold the same shorts with a plain pinch. E003a replays those demonstrations in our simulator setup, with no model.

Does our setup grasp cloth the way the recording setup did?

Wait for Nathan's go-ahead before launching cloud jobs.

| | |
|---|---|
| Status | Built on 2026-11-29. Not yet run |
| Controller | None. Recorded joint commands, sent through the bridge |
| Run | The 25 demonstrations of `Pant_Short_Seen_0`, each from its recorded start |
| Model spend | None |

## What the demonstrations do

From the joint data of the 25 demonstrations on `Pant_Short_Seen_0`, run through our arm model. The grasp detector found 13 left-arm and 10 right-arm grasps, so these are typical values.

| | Demonstrations | Agent, first attempts in E003 |
|---|---|---|
| Approach | Near vertical | Near vertical |
| Fingertip height at close | 8 to 12 mm above the table | 9 mm |
| Grasp point | 3 to 4 cm in from each corner, 2 to 3 cm inside the near edge | On the outer corners |
| Jaw opening before close | 0.40 to 0.48 rad | 0.53 to 0.75 rad |
| Closing | About 15 steps | 22 to 37 steps |
| Lift after closing | 5 to 6 cm in 12 steps | 3 to 5 cm in 60 steps |

A whole demonstration takes 128 to 216 steps. Both grippers pinch the near edge, lift, carry it about 16 cm to the far side and let go 8 to 11 cm above the table.

The agent tried the same kind of pinch and reported that it did not hold. The differences are where it grasped and how fast it moved. Which of these matters is not known.

## The test

For each demonstration the garment is placed at its recorded start pose and the recorded commands are sent one per simulation step, as LeHome's own replay tool does. The last command is then held for 60 steps so the scorer, which looks every 30 steps, sees the finished fold.

| Outcome | Meaning |
|---|---|
| Most demonstrations fold | The simulator setup is sound. The agent's grasps are the problem, and the table above says what to compare |
| Few or none fold | Our setup differs from the recording one in a way that breaks grasping. No model would have succeeded until that is found |

A middling result would need the replay videos to interpret. Open-loop replay of cloth is not guaranteed to repeat exactly, so less than 25 of 25 is expected even in a sound setup.

## What was checked first

- **Which demonstration is which.** The merged dataset does not label episodes by garment. Its episodes 0 to 24 match the organizers' per-garment dataset for `Pant_Short_Seen_0` in length and start pose, and episodes 25 to 49 match `Pant_Short_Seen_1`.
- **The arms start in the same place.** Our simulator's starting joint angles match the demonstrations' first frame to 0.01 rad.
- **The placement is recorded.** The job reports how far each garment's start pose was from the one requested.

Not checked until it runs: that setting the pose inside the simulator's reset works in Isaac. A local test covers the bridge and the replay loop against a fake simulator.

## Running it

```bash
uv run --with pyarrow --with pandas python scripts/extract-demos.py DATA.parquet GARMENT_INFO.json Pant_Short_Seen_0 pant_short results/demos/pant_short_seen_0.json
~/.local/share/uv/tools/skypilot/bin/python scripts/submit-practice.py --replay-demos results/demos/pant_short_seen_0.json
```

The first command needs the joint data and `garment_info.json` from the `pant_short_merged` folder of the [organizers' dataset](https://huggingface.co/datasets/lehome/dataset_challenge_merged). The extracted file is already at `results/demos/pant_short_seen_0.json`, which git ignores.

The replay skips the planner check and the practice session. Expected cost is under $1 of VM time, an estimate, with about 5,700 simulation steps.
