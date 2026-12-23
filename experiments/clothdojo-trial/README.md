# ClothDojo trial

**Question.** Is ClothDojo's cloth realistic enough to replace our hand-built garment, and can its fingers hold and release cloth by friction?

**Known before running.** ClothDojo pins cloth to the gripper with springs (`sim/grasp.py`): up to 32 vertices, capped at 0.2 N each, and finger-cloth collision is off for 1/6 s after release. Our rules forbid attaching cloth to fingers. FabricBench reports 0/45 releases for stock Newton Style3D, the solver family ClothDojo forks.

**Two runs, same garment and start.** 60 s of flattening as shipped, then with the springs disabled. The bundled policy was trained with springs, so judge the second run on grip and release, not on task success.

| Check | Continue if |
|---|---|
| Cloth | Owner judges it realistic in the video |
| Hold, friction only | `held_fraction` at least 0.8 on most grips that touched cloth |
| Release, friction only | Cloth clears the finger within 1 s of opening |
| Stability | `finite` is true and both runs finish |

If only the as-shipped run passes, use ClothDojo for garments and ideas, not as our physics.

**VM.** One on-demand L4, `g2-standard-12`, US first, then Canada, Europe, Taiwan and Mumbai, 120 GB disk, no Google credentials on the machine.

| Cost | Estimate |
|---|---:|
| Rate, including disk and IP | $1.02 to $1.20/hour |
| Expected, 1.25 to 2.25 hours | $1.40 to $2.85 |
| Compute limit, 3 hours, enforced by GCP | up to $3.75 |
| Stopped disk until deleted | about $0.40/day |

Prices are from the SkyPilot catalog of 23 December 2026 plus list prices for disk, IP and transfer. Run times on an L4 are estimates; the authors tested an RTX 5090 D.

**Stop conditions.** Any failed step ends the job. Each simulation stops at 25 minutes. The VM shuts down 20 minutes after the job ends, and GCP stops it at 3 hours regardless. A relaunch needs new approval. The launcher searches for a free L4 for at most 6 hours and creates one VM at most.

```bash
bash experiments/clothdojo-trial/trial.sh plan
```

After approval: `launch --approved`, then `status`, `collect`, `delete`.

## Result, 23 December 2026

One garment, one start, one attempt per run. The VM ran 81 minutes, about $1.65.

| | As shipped | Springs off |
|---|---:|---:|
| Finished, all values finite | yes | yes |
| Spring attachment recorded | yes | never |
| Closings that touched cloth | 22 | 35 |
| `held_fraction` at least 0.8 | 22 | 20 |
| Raised holds (hand over 25 cm up, 0.5 s or longer) that kept cloth throughout | 14 of 14 | 8 of 9 |
| Slip during kept raised holds, median of 20 nearest points | 0.7 to 1.8 cm | 0.9 to 2.7 cm |
| Shirt at 60 s | crumpled | mostly spread out |

With springs off, all 19 closings that held at least 0.8 and later opened released within 0.26 s. The hold and release criteria pass. The owner judged the cloth "not perfectly realistic but significantly better than what we had before". All criteria pass.

Not tested: squeeze force against a real gripper, heavier or multiple garments, a basket, YAM, repeatability. Many springs-off closings were small adjustments on the table, so the raised holds are the stronger evidence.
