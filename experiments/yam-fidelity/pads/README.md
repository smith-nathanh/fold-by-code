# YAM pad pressure and 2,000 Hz extraction

[Study design and commands](../../../tasks/laundry/fidelity/README.md#pad-footprint-and-compression-study) · [84 probe results](probes.csv) · [240 force samples](curves.csv) · [500 Hz comparison](../README.md)

**One of four replays met the extraction criteria. None passed both extraction and force balance.** [Station results](#station-replay)

## What changed at the fingers

The original area estimate divides the area around a cloth vertex among its contacts. It can credit more fabric than fits under a pad. The projected model clips cloth triangles to the broad pad face. For our flat strip the overlap is 14.4 × 12.2 mm, or 175.68 mm² per side. At 2.4 mm of symmetric closure the assumed pressure is 28.8 kPa. Multiplying by the overlap predicts 5.06 N per pad. The simulation reproduces it on both meshes.

![Force versus closure at three layer counts](curves.svg)

The solid and dashed blue curves coincide for a single layer. Closure is relative to the initial gap for that stack. The figure shows loading only. Both loading and unloading are in the CSV. The same gap is a much less reliable predictor of force on a stack.

| 2.4 mm closure | Original, 20 mm | Original, 10 mm | Projected, 20 mm | Projected, 10 mm |
|---|---:|---:|---:|---:|
| 1 layer | 4.98 N | 1.35 N | 5.06 N | 5.06 N |
| 2 layers | 3.69 N | 1.19 N | 3.38 N | 3.79 N |
| 4 layers | 1.71 N | 1.07 N | 1.52 N | 2.32 N |

The modeled pressure law and thickness are assumptions. These checks measure numerical consistency. We have no physical force, thickness or pull-out measurements from a YAM gripper.

## Force control and release

The projected model reached 5 N on a single layer at gaps of 7.615 and 7.614 mm and passed the hold and release checks on both meshes at 32 and 64 iterations. A second variant with 1.5 mm pad clearance reached the same force at gaps of 0.634 and 0.625 mm at 32 iterations. A successful grasp by itself cannot identify which thickness is physically appropriate.

The broad-face-only clearance experiment retained the old edge treatment. It registered force before the pads should have squeezed, then became unstable on two of the coarse 5 N stack tests. Both failures remain in the results. Applying the same clearance to all pad surfaces eliminated the spurious initial force on a flat layer.

**Multiple layers remain unresolved.** At a light 0.08 N preload, both projected variants on both meshes first lost one layer at a 0.151 N applied load, and lost the first strip from two- and four-layer stacks at 0.301 N. The pull test doubles the load every 50 ms, so these are coarse thresholds. At 5 N none of the two- or four-layer projected tests passed the combined load, hold, force and release checks. Some four-layer tests reached the fixture's closing limit without producing the target force.

| Doubled strips, projected pads | 1 N, 20 mm | 1 N, 10 mm | 5 N, 20 mm | 5 N, 10 mm |
|---|---:|---:|---:|---:|
| 32 iterations | 22.4% | 11.5% | 81.8% | 274.4% |
| 64 iterations | 2.0% | 2.3% | 13.3% | 136.1% |
| 128 iterations | 9.5% | 6.0% | 8.4% | 47.2% |

These are errors in vertical support relative to stack weight. The threshold is 5%. Both meshes pass at 1 N and 64 iterations but lose that agreement with more effort. At 5 N and 32 iterations, only the coarse mesh passes release. All six 5 N conditions miss the support requirement.

## Station replay

The source is practice 000, seed 1001. All four replays start from the initial drop with the same two shirts and command stream. Each 500 Hz endpoint is preserved exactly, with three linear intermediate targets. Both arms and cloth step at 2,000 Hz with 32 cloth iterations from the start. Geometry is checked at all 21,600 steps. The force check compares hand support with weight plus the observed momentum change over the last 200 ms of the programmed pause. One load and one open-loop plan cannot estimate success on new baskets.

| Contact model | Upper shirt in target | Lower shirt always contained | Peak p99 strain | Force error | Task passed |
|---|---|---|---:|---:|---|
| [Rest area](station/area2k.json) | No | Yes | 15.07% | 4.72% | No |
| [Projected face](station/pad2k.json) | Yes | No | 17.05% | 18.26% | No |
| [Reduced clearance on broad faces only](station/thin2k.json) | No | No | 14.90% | 3.73% | No |
| [Reduced clearance on all pad surfaces](station/shell2k.json) | Yes | Yes | 13.80% | 91.14% | Yes |

The area baseline overshot the target by 20.4 mm and the broad-face-only variant by 6.7 mm. In both projected-face and broad-face-only runs, the lower shirt briefly rose 11.4 mm above the rim and settled back inside. The projected-face landing remained bunched to 205 mm high. The all-sides variant kept the other shirt below the rim by just 0.92 mm, cleared the wall by 4.96 mm, maintained a pinch for 288.5 ms through the crossing and finished 5.95 mm inside the target. These are small margins.

**None qualifies for training.** The only task success needed 0.240 N support and reported 0.461 N. Even the 4.72% baseline mean conceals variation. Its four consecutive 50 ms subwindows have errors up to 13%. This shorter-window check is diagnostic and does not change the original gate.

### Decision

Keep projected area for investigating pad pressure and retain the fixed 500 Hz benchmark for development. No backend change for training. A 2,000 Hz replay took about 52 minutes on the local CPU with concurrent work. Doubling or quadrupling solver effort without isolating the remaining error is expensive.

Next, compare the same two-layer pinch with self-contact active and with a single mass-matched sheet. Record momentum change, pad reactions and cloth-to-cloth impulses at every tick. Use that comparison to distinguish internal layer contact errors from pad force reporting or coupling errors. Before a physical accuracy claim, measure actual pad force versus jaw gap and pull-out load on one, two and four fabric layers.
