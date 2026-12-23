# ClothDojo trial (prepared, not launched)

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

**VM.** One on-demand L4, `g2-standard-12`, US regions, 120 GB disk, no Google credentials on the machine.

| Cost | Estimate |
|---|---:|
| Rate, including disk and IP | about $1.02/hour |
| Expected, 1.25 to 2.25 hours | $1.40 to $2.40 |
| Compute limit, 3 hours, enforced by GCP | about $3.20 |
| Stopped disk until deleted | about $0.40/day |

Prices are from the SkyPilot catalog of 23 December 2026 plus list prices for disk, IP and transfer. Run times on an L4 are estimates; the authors tested an RTX 5090 D.

**Stop conditions.** Any failed step ends the job. Each simulation stops at 25 minutes. The VM shuts down 20 minutes after the job ends, and GCP stops it at 3 hours regardless. A relaunch needs new approval.

```bash
bash experiments/clothdojo-trial/trial.sh plan
```

After approval: `launch --approved`, then `status`, `collect`, `delete`.
