# A reference controller for basket extraction

**The depth-guided controller made 15 controlled transfers on 20 unseen two-shirt drops. Seven passed every check.** On the same loads the original fixed pinch made one controlled transfer and zero clean transfers. Both ran on NeDO using the local CPU. No GPU jobs or human demonstrations were used.

Watch the same load with both controllers (local `media/extraction-controller.mp4`) · [All 40 test attempts](extraction-controller-test.csv) · [Training attempts](extraction-controller-train.csv) · [Run the task](../tasks/laundry/README.md)

## Results

| Outcome on seeds 100–119 | Fixed pinch | Depth and force feedback |
|---|---:|---:|
| Upper shirt on the work surface at the end | 6/20 | 18/20 |
| Controlled transfer of just the upper shirt | 1/20 | 15/20 |
| Clean transfer, including all physics checks | 0/20 | **7/20** |

Each trial gets one attempt. The [original scoring rules](basket-extraction.md#how-a-trial-earns-credit) apply throughout. The reference must extract the originally upper shirt, keep every vertex of the other inside, clear the rim, maintain opposing jaw forces through the carry and release on the work surface. The clean score also checks cloth strain, crossings, box intrusion and buffer capacity. All 20 pairs had identical cloth positions, jaw paths and measured forces through the decision at 0.60 s. The baseline ran through the original fixed-motion entry point. No test score was used to tune the controller.

In the video, seed 103, the fixed pinch misses the shirt. The new controller selects a patch 11.9 cm right of center. The shirt clears the rim by at least 10.0 cm during the raised pause. The other shirt stays inside. This is a successful example selected after scoring.

## Why the clean count is lower

Eight of the 15 controlled transfers failed the 15% strain check. In four of those cases the excess strain happened only during the initial drop, in three only after the controller took over and in one during both phases. The other five test attempts include two misses, two cases where part of the lower shirt rose above the rim, and one case where opposing force failed for a single 300 Hz step.

**The proposed target of 16 clean transfers was impossible on these starts.** Eight of all 20 loads exceeded the strain limit before the controller's first action. We reproduced those same eight failures by running just the common drop without a policy.

We kept all 20 cases in the headline rate. Among the 12 starts that passed the initial strain screen, the new controller achieved 7 clean transfers and the fixed pinch achieved 0. That breakdown is diagnostic. For future comparisons, report load-generation failures separately, check initial physics before exposing a load to either controller and reserve new eligible loads before tuning.

## What changed

The [reference policy](../tasks/laundry/depth.py) uses one overhead depth image to locate a raised strip of cloth. It looks for lower fabric on both sides and discounts long reaches. It never sees garment identity, mesh vertices, a seed or the score. A [gripper regulator](../tasks/laundry/control.py) uses the preceding summed force reading from each finger to adjust the opening at 300 Hz toward a 6 N target. Simulated loads can exceed that target.

Development used drops 0–4. Fixed apertures sometimes crushed the cloth or lost their grip during transport. The selected version starts lifting during closure and allows the opening to narrow as the fabric shifts. All five practice loads reached the table and four passed the complete screen. The fifth stayed gripped but briefly dipped 1.4 mm below rim height during the pause and exceeded the strain limit. We then froze the controller. Its grasp location, approach, closure, feedback and release height all differ from the baseline. This comparison measures the complete controller and cannot isolate the contribution of any single change.

## Demonstrations and limits

On a separate ten training drops (seeds 5–14), the controller made nine controlled transfers. Six passed the complete physics screen and were exported. Three exceeded the strain limit. In the remaining attempt the controller took the lower shirt instead. That attempt was excluded because this fixture requires the upper shirt.

Each demonstration contains two RGB-D views, the gripper pose and summed per-jaw force, plus commands aligned to the following interval. All six decision frames reproduced the recorded grasp choices. Every action chunk was checked against the original 300 Hz commands. No test episode entered the training dataset. No imitation model was trained.

This is a synthetic, fixed-time, single-pick task with ideal depth, two small shirts of one shape and kinematically driven fingers. It establishes a reference point for further controller development. Articulated arms, real sensors, general garment diversity, layout, folding and stacking remain untested.
