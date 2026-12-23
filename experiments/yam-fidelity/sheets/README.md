# Cloth against cloth in the dual YAM station

The previous pad fix left a separate problem between garments. On the same 60 mm square patch at 0.3 mm compression, halving the mesh spacing increased the predicted load more than tenfold. The new optional `nedo-layers` model scales the pressure by the area represented by each contact and remembers tangential displacement until slip or separation. It passes [48 required checks](gate.json). The frozen VBD benchmark is unchanged.

[All 84 trials](checks.csv) · [Compression curves](pressure.csv) · [Protocol and reproduction](../../../tasks/laundry/fidelity/README.md) · [Previous gripper study](../pads/README.md)

## Two independent sheets

Both models used 2,000 Hz and 32 iterations here. Each cell gives the 20 mm and 10 mm results in that order.

| Measurement | Prior pad fix | With inter-sheet contact | Target |
|---|---:|---:|---:|
| Normal force at 0.3 mm, aligned (N) | 4.435 / 46.116 | 6.480 / 6.480 | 6.48 |
| Same with a 3 mm shift (N) | 2.293 / 16.531 | 6.480 / 6.480 | 6.48 |
| Mean drift at 0.9× friction limit (mm/s) | 6.886 / 6.835 | 0.079 / 0.080 | <0.1 |
| Final speed at 1.1× (mm/s) | 86.67 / 89.89 | 81.51 / 81.84 | 78.48 ±10% |
| Final speed at 1.5× (mm/s) | 392.67 / 401.17 | 394.79 / 393.95 | 392.40 ±10% |

The prior model passed 2/12 tests. The new model passed 12/12 at each of 32, 64 and 128 iterations. The pressure target follows an assumed quadratic law. This verifies numerical consistency against that law. Physical calibration still needs real compression and pull-out measurements.

## Grasp, suspend and release

Vertical force imbalance as a percentage of suspended weight (limit 5%). All sixteen grips also passed squeeze, slip and release checks.

| Layers and squeeze | 20 mm, 64 | 20 mm, 128 | 10 mm, 64 | 10 mm, 128 |
|---|---:|---:|---:|---:|
| 2 at 1 N | 0.034% | 0.035% | 0.034% | 0.033% |
| 2 at 5 N | 0.058% | 0.034% | 0.033% | 0.034% |
| 4 at 1 N (supplementary) | 0.037% | 0.035% | 0.030% | 0.034% |
| 4 at 5 N | 0.122% | 0.036% | 2.188% | 0.030% |

The earlier 1 N failure at doubled iterations is resolved in this fixture. The fine four-layer case still shows sensitivity to iteration count despite passing both thresholds. These are flat, separate strips. Folds within one connected shirt retain NeDO's original self-contact law. The new model samples one nearest patch per opposing garment and can miss multiple folds or edge crossings.

Newton 1.8's stock Style3D failed all eight 5 N grasp trials at 10 and 20 nonlinear iterations. None passed release. Its supported-sheet fixture also failed all twelve tests. This is a diagnostic comparison with different material laws, an approximate support and reconstructed pad forces. It does not establish a general ranking of solvers.

## Station result on practice 000

**Neither replay qualifies for training.** Both moved the upper shirt to the work surface, released it and kept the lower garment inside the basket. Only the recorded commands passed the task's geometry criteria. Both failed vertical force balance.

| Measurement | [Recorded](recorded.json) | [Fresh depth plan](replanned.json) |
|---|---:|---:|
| Lower shirt margin below rim | 2.89 mm | 7.82 mm |
| Upper shirt clearance across exit wall | 4.87 mm | 4.84 mm |
| Sustained pinch through crossing | 288.5 ms | 289.0 ms |
| Peak 99th-percentile strain (limit 15%) | 14.14% | 15.54% |
| Detected crossing frames, within or between shirts | 0 | 0 |
| Mean expected / measured vertical support | 0.237 / 0.221 N | 0.260 / 0.341 N |
| Absolute discrepancy as fraction of shirt weight (limit 5%) | 6.76% | 33.26% |
| Final height of released upper shirt | 52 mm | 170 mm |

Both runs used local CPU, 2,000 Hz and 64 iterations throughout. The [pair check](pair.json) verified identical cloth and robot motion during the initial 1,200 ticks and all 21,600 commands per run. First we replayed the archived 500 Hz commands with linear interpolation. Then the original controller [planned once](plan.json) at 0.6 s from the fresh overhead depth image. The only material command difference was wrist yaw, up to 6.36°. This is one seed and two related plans. Only the isolated grips were checked at doubled solver effort.

The 200 ms force audit uses weight plus vertical momentum change while the shirt hangs free. The recorded error reached 32.9% in one 50 ms quarter. The new plan exceeded 14% in every quarter. The shirt was isolated from the basket and the other garment during this window. Direct inter-garment support cannot explain that difference during the hold. Check folded layers within one garment, moving pad contact and solver convergence before tuning the controller. The tall heap after replanning also warrants a drape and collapse test.

## Handoff for the full-size shirt

The two station captures above use the original practice garment. It measures 320 × 240 mm with 346 vertices, 644 triangles and 24.67 g of mass. The separate apparel prototype inspected during the run had 920 × 720 mm flat dimensions, 2,409 vertices, 4,710 triangles and 125.83 g of Newton particle mass at 20 mm spacing. The two assets describe different tasks. Keep separate benchmark IDs and initial states.

1. Preserve the apparel builder's seam hinges, particle masses, rest geometry and contact spacing when connecting it to the station. Passing its arrays through the existing generic panel constructor would discard those settings. New station captures include per-particle masses in kg for the weight and momentum checks. The legacy 0.20 kg/m² calculation would assign the prototype 167.72 g. Both captures in this report predate that metadata and use the appropriate legacy calculation.
2. The fixture's 5 mm contact spacing exceeds the new fabric's proposed 2 mm. Pass the intended spacing to both the cloth builder and solver, review pad onset separately, then repeat pressure, slip, grip and release tests with matching density, spacing and meshes. The 48 checks only qualify the settings in this report.
3. Both shirts have welded seams. Each shirt is one connected component, so a pinch through front and back exercises the old within-shirt law. Add a folded or sewn two-ply strip and a four-ply fold to test that specifically. Check for crossing near openings, stretched seams and spurious adhesion on release.
4. The old drop generator indexes 17 fixed grid columns. Use a new reproducible drop for the larger outline. Check basket fit and sustained clearance through the lift before controller search. Keep the paired replay protocol within each asset version. The archived small-shirt commands are only a diagnostic baseline.
