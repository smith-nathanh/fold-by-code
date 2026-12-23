# Can a YAM extraction become a training demonstration?

**Latest** · [Inter-garment contact and paired station replays](sheets/README.md). Both transferred one shirt. Neither passed the force audit.

**Follow-up** · [Measured pad compression and four 2,000 Hz station replays](pads/README.md). One replay met the extraction criteria. None met the combined force and task requirements.

**Keep the current controller benchmark frozen. No demonstration is approved.** On practice load 000 the original controller puts one shirt on the table and leaves the other in the basket. During a 200 ms pause the lifted shirt needs 0.244 N of vertical support. The simulator reports 0.045 N. This 82.4% discrepancy relative to the weight disqualifies all 100 training samples reconstructed from that run.

Keep MuJoCo for the arms. Continue work on NeDO with tangential contact history and area weighting. Use VBD for comparison. The biggest remaining question is whether a moving pad can squeeze cloth at the loads seen in the station without producing spurious forces. Resolve that before scaling demonstration generation or expanding the garment set.

[Reproduction and definitions](../../tasks/laundry/fidelity/README.md) · [596 fixture measurements](fixtures.csv) · [Configuration summary](configurations.csv) · [112 paired comparisons](sensitivity.csv) · [Station audits](station/) · [Export review](review.json)

## Same robot commands, different physics

The reference is practice index 0, seed 1001. Every replay starts before the drop. The initial positions, rest mesh, faces, item boundaries, timestamps and 5,400 commands match exactly. The 8-iteration VBD repeat also exactly reproduced all 12 recorded motion and feedback arrays. Fourfold solver effort applies from the start, including settling. This measures sensitivity of a frozen plan. A controller that replanned from the new camera images could choose a different grasp.

| 500 Hz station | One landed | v1 success | Peak p99 strain | Support needed / reported, N | Error / weight | Wall min |
|---|---|---|---:|---:|---:|---:|
| [VBD 8](station/vbd8.json) | Yes | Yes | 11.91% | 0.244 / 0.045 | 82.4% | 11.4 |
| [VBD 32](station/vbd32.json) | Yes | Yes | 11.83% | 0.243 / 0.318 | 31.0% | 35.8 |
| [NeDO 8](station/nedo8.json) | Yes | No | 15.21% | 0.235 / 0.171 | 26.6% | 4.3 |
| [NeDO 32](station/nedo32.json) | No | No | 14.49% | 0.238 / 1.107 | 358.8% | 14.6 |
| [NeDO anchored 32](station/anchored-station32.json) | Yes | No | 16.37% | 0.241 / 1.202 | 397.0% | 14.3 |
| [NeDO area 32](station/area-station32.json) | Yes | Yes | 14.24% | 0.235 / 0.131 | 42.9% | 13.7 |

Three of six replays passed the extraction benchmark. None passed the force check. Even for the two VBD transfers, increasing solver effort changed the mean jaw gap during the pause from 12.6 to 20.7 mm and the mean weaker-jaw reaction from 5.12 to 8.71 N.

The shirt weighs 0.242 N. The required support includes vertical momentum change. The v1 benchmark checks placement, continuous opposing grip, rim clearance and geometry, including a 15% strain limit. Physics review additionally requires under 5% force error. A mean can hide large oscillations. The area variant reports 3.52 N standard deviation of net vertical support during the pause. Wall times include simulation and controller target processing under concurrent CPU work, excluding the subsequent geometry audit. They are indicative only. One practice load gives no estimate of extraction success rate. No held-out controllers or loads were used.

## Where false grip comes from

The plate test removes robot motion entirely. This independent test uses a horizontal acceleration, 0.6 effective friction and 300 ms of loading. Its reference speeds differ from those in the earlier external report. All values below are mm/s on a 20 mm mesh at 500 Hz. The first two columns measure drift and the last two measure final speed.

| Solver and iterations | 0.5× | 0.9× | 1.1× | 1.5× |
|---|---:|---:|---:|---:|
| Target | <0.1 | <0.1 | 176.6 ± 10% | 882.9 ± 10% |
| VBD 8 | 1.41 | 2.57 | 3.2 | 4.6 |
| VBD 32 | 2.85 | 6.19 | 9.2 | 28.8 |
| VBD 128 | 2.92 | 6.79 | 167.8 | 854.5 |
| NeDO 8 | 3.64 | 11.59 | 46.0 | 475.2 |
| NeDO 32 | 2.99 | 6.96 | 186.9 | 883.7 |
| NeDO quadratic 32 | 3.23 | 8.60 | 18.7 | 906.5 |
| NeDO anchored 32 | 0.05 | 0.37 | 182.7 | 882.6 |
| NeDO area 32 | 0.01 | 0.03 | 179.6 | 871.0 |

The v1 default allows a heavily overloaded patch to reach only 0.52% of the expected speed. More VBD iterations restore sliding but leave creep. Lowering the friction smoothing parameter to 0.0001 leaves VBD 32 at 26.1 mm/s under 1.5× load. Switching the penalty or reducing collision radius alone also fails the set of checks.

The area prototype stores a tangential spring at each rigid contact and scales the normal penalty by a share of the mesh rest area. [FabricBench, Appendix B.3](https://arxiv.org/html/2611.31577v1) motivated the area experiment. This is our own approximation in NeDO. On the finer 10 mm mesh at 500 Hz and 32 iterations, 0.9× drift jumps to 117.8 mm/s. Even after ramping the load it reaches 220.7 mm/s. At 1,000 Hz and 64 iterations, all four plate checks pass at both spacings. The fine mesh gives 0.009, 0.030, 181.7 and 881.1 mm/s respectively.

## Why measure squeeze separately?

A 0.3 mm closure past nominal contact gives the single layer 0.0585 N per pad on the 20 mm mesh and 0.0154 N on the 10 mm mesh with the area prototype at 500 Hz and 32 iterations. The two-layer hold changes from success to loss. Both four-layer stacks fall. Fixed-gap results expose sensitivity to mesh and contact geometry. A stack may physically slip when squeeze is low.

Regulating the pads to 0.08 N instead lets all three stacks hold and release on both meshes at that setting. Peak measured drift among those six stacks is 0.425 mm over 200 ms. In a separate fixed-gap pull test the one- and two-layer coarse stacks first escape at the 0.151 N load step. These are synthetic strips and a stepped load. Physical pad force and fabric thickness still need calibration.

### Test the force range the robot actually uses

The smaller of the two outward jaw reactions averaged 5.12 N in the original hold. The area variant reached 6.96 N. An isolated 0.08 N pinch is too light to qualify either. On the coarse mesh we tested VBD, NeDO, anchored NeDO and area-weighted NeDO each at 8, 32 and 64 iterations. Each cell counts settings passing squeeze tracking, slip, force balance and release. These are different configurations, not repeated trials.

| Physics frequency | 0.08 N | 1 N | 5 N |
|---|---:|---:|---:|
| 500 Hz | 8/12 | 6/12 | 0/12 |
| 1,000 Hz | 9/12 | 7/12 | 2/12 |
| 2,000 Hz | 8/12 | 7/12 | 6/12 |

At 1,000 Hz the area variant passed 5 N at 32 iterations but doubling the iterations raised the vertical residual from 1.63% to 49.73%. At 2,000 Hz the same comparison yielded 0.41% and 0.03%. On the 10 mm mesh all six high-load area tests hit the fixture's 5 mm minimum gap and averaged only 4.17–4.25 N. That limits what we can conclude about force balance at 5 N. Four layers under light force control released cleanly at both resolutions and both tested schedules, 500 Hz × 32 and 1,000 Hz × 64.

## Material response

For the default 100 mm free span under 5g, the axial estimate is 0.221 mm. VBD 8 gives 0.484 mm and NeDO 32 gives 0.211 mm. At 4× stretch stiffness NeDO 32 gives 0.067 mm. The cantilever still oscillates over the measurement window. Its mean tip deflection alone cannot identify bending stiffness. The isolated hinge supplies a quantitative check. NeDO first passes at 64 iterations at both spacings in the tested grid. VBD first passes at 64 on 20 mm and 128 on 10 mm. These tests establish numerical behavior against simplified models. Physical validation needs measured garments and pads.

## Decision for the next iteration

Use **NeDO area at 2,000 Hz × 32** for the next contact experiments. Check against 64 iterations. Both schedules passed all four plate checks at both mesh spacings, 16/16 in total. At 32 iterations, the 20 mm and 10 mm plates reached 884.7 and 883.6 mm/s under the 1.5× load. They took approximately 34 and 101 CPU wall seconds per simulated second respectively. Doubling effort raised these costs to 64 and 188. In this first comparison the robot ran at 500 Hz. See the [2,000 Hz follow-up](pads/README.md). A higher rate increases cost and changes the coupling to the arms.

1. Measure the pad footprint and force versus closure on one, two and four layers. Separate the numerical collision radius from physical thickness. Test whether integrating only the portion of triangles under a pad reduces the current dependence on mesh spacing.
2. Require matched loads, stable support, clean release and comparable pull-out curves across both meshes. Reject a saturated fixture even if the vertical residual looks small.
3. Replay the station from the initial drop with smaller coupled steps. Retain the 500 Hz action contract and audit every physics substep. Repeat on additional practice loads only after the single-load hold is credible.
4. Require physical pad and garment measurements and independent replays before approving demonstrations. Keep controller feedback and the held-out set separate from the physics checks. A single successful replay cannot certify transfer.

The export review records explicit decisions by trajectory hash. A false entry means the evidence required for approval is missing or failed. The old benchmark score and previously written samples are preserved for diagnostics. No existing training capture is approved.
