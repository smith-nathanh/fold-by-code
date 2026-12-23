# Better cloth settling removes eight early failures

On the [same 20 loads](extraction-controller.md), all 20 passed the strain check before the first action. The guided controller made **10 clean extractions out of 20**, up from 7. It also lost more shirts during the lift or carry. The proposed goal of 16 clean transfers remains unmet.

[Paired results for all attempts](extraction-settling-test.csv) · A transfer that now passes, load 102 (local `media/extraction-settling.mp4`) · A lost grip, load 110 (local `media/extraction-settling-slip.mp4`)

## What changed in the simulator

The original drop failed on seeds 102, 106, 109 and 115–119. The violations lasted one to six steps. At each worst frame we inspected the 20 most strained edges. Of the 160 edges across these loads, 155 were compressed and 155 belonged to the lower shirt. The spikes occurred during impact, well before the fingers touched cloth. Waiting longer to take the observation would leave those spikes in the full-episode score.

We tried eight configurations on practice seeds 0–4 and training seeds 11 and 13. These include two known difficult drops. We chose the lowest tested iteration count that cleared every drop and reduced residual motion without changing cloth properties. Values below are medians across these seven development loads.

| Drop configuration | Strain failures | Peak impact strain | Speed near observation |
|---|---:|---:|---:|
| Original, 4 iterations | 2/7 | 13.33% | 45 mm/s |
| Higher contact damping | 2/7 | 13.27% | 67 mm/s |
| Higher membrane damping | 3/7 | 14.13% | 50 mm/s |
| Quadratic air resistance | 1/7 | 13.03% | 50 mm/s |
| Stiffer membrane | 0/7 | 12.25% | 60 mm/s |
| 600 Hz, 4 iterations | 0/7 | 6.99% | 167 mm/s |
| **300 Hz, 8 iterations** | **0/7** | **5.39%** | **14 mm/s** |
| 300 Hz, 12 iterations | 0/7 | 3.04% | 7 mm/s |

The [extraction runner](../tasks/laundry/extract.py) now gives NeDO eight iterations on steps 1–180, including the observation at 0.60 s. [The simulator](../tasks/laundry/experiment.py) returns to four iterations at step 181 in the same world. No state reset, waiting period, material change or strain exemption was added. This adds 720 solver iterations to the original 4,680 per episode, about 15% more iterations. Wall time depends on the machine and concurrency.

## Same loads, different settled shapes

The rerun used one CPU attempt per controller on each of seeds 100–119. All 40 simulations completed. The [report](../tasks/laundry/report.py) checked both runs against the original captures. The two shirts started with identical vertex positions, rest meshes and topology for each seed. The station, timing, prescribed jaw paths through the observation and complete fixed trajectories matched. Package versions matched. The recorded hashes for the guided controller, camera, scene, scoring and intersection code were unchanged. The historical fixed runner did not record source hashes.

Within each schedule, both controllers received identical cloth positions, jaw motion and measured forces through 0.60 s on all 20 pairs. There was no measured jaw force in that interval. Between schedules the cloth was free to settle differently. No seed was replaced, retried for credit or exported as training data.

| Across the 20 loads | Original drop | Revised drop |
|---|---:|---:|
| Loads passing the initial 15% strain limit | 12/20 | **20/20** |
| Median peak strain including the starting shape | 14.72% | 12.53% |
| Median peak strain during impact | 14.57% | 5.34% |
| Median speed over the last 50 ms | 60.8 mm/s | 14.2 mm/s |
| Median drift over the last 100 ms | 4.84 mm | 0.72 mm |
| Median upper-shirt height at the 99th percentile | 58.3 mm | 48.3 mm |

Strain is the 99th percentile of absolute relative length change across unique mesh edges per step, then the maximum over time. The impact window of 0.16–0.60 s isolates landing for diagnosis. The grade always uses the full 3.90 s, including the starting mesh. Speed is the mean magnitude of per-vertex velocity from consecutive frames. Drift is mean vertex displacement between 0.50 and 0.60 s. Height is measured from the basket floor at 0.60 s. The independent drop check reproduced both schedules' pre-action peak strains exactly for seeds 102 and 118.

## What the controllers did

| Controller and drop iterations | On table | Controlled transfer | Clean transfer |
|---|---:|---:|---:|
| Fixed pinch, 4 | 6/20 | 1/20 | 0/20 |
| Fixed pinch, 8 | 1/20 | 0/20 | 0/20 |
| Depth and force feedback, 4 | 18/20 | 15/20 | 7/20 |
| Depth and force feedback, 8 | 14/20 | 12/20 | **10/20** |

The [original rules](basket-extraction.md#how-a-trial-earns-credit) require a controlled transfer to clear the rim, maintain opposing contact, retain the lower shirt and release the upper shirt on the work surface. A clean transfer must also pass the full physics checks.

The guided policy favors a raised patch. The median height of the upper shirt fell by about 10 mm at the 99th percentile, and 19 of 20 chosen grasp points moved more than 20 mm. The median change in grasp position was 77 mm. A change in the drop affects both the grasp opportunity and the policy's response. This experiment cannot separate those effects.

Four guided transfers stayed clean, six became clean and three lost their clean result. Of the eight previously disqualified starts, three now finish cleanly. The ten failures across all 20 revised loads break down as follows.

| Revised guided result | Seeds | Evidence |
|---|---|---|
| Lost grip before the raised pause | 108, 109, 110, 112, 119 | All had opposing contact earlier, then none at 1.60 s. The shirt failed the clearance check. |
| Lost opposing force during carry | 114, 117 | First loss at 2.727 and 2.160 s respectively. Only 114 ended on the table. |
| Disturbed the other shirt | 107 | The lower shirt rose above the rim. |
| Controlled transfer with excess strain | 106, 118 | Peak post-decision strain reached 16.0% and 23.2% respectively. |

The videos show two examples selected after scoring. Both sides use the same guided policy. On 102 both runs complete the transfer, while peak strain falls from 15.71% to 11.13%. On 110 the original run succeeds and the revised run loses the shirt. The replays draw the basket walls behind the cloth for inspection.

## How far this is from a robot

The visible blocks are the contact bodies. Each is a 24 × 56 × 110 mm kinematic box, with no palm, linkage, wrist, or arm. The regulator can adjust future commands but collisions cannot push the fingers off their prescribed path. At the decision on load 102, downward speed changes from 0.746 to 0.034 m/s in one 3.3 ms step. The median peak acceleration of the midpoint across the revised guided runs is 214 m/s². Peak opening speed reaches 1.16 m/s. The signed squeeze signal reaches 25.1 N on load 110 before regulation begins at 0.86 s. The controller's 6 N target does not cap contact force.

These motion diagnostics are included in the CSV. Squeeze averages the two signed inward load readings across both shirts, matching the regulator. The separate peak jaw force measures the largest single-finger reaction magnitude on the upper shirt. Neither is a calibrated hardware reading.

**Next simulator milestone.** Keep this fixture as a cloth regression test. For robot feasibility, model the physical gripper, linkage, palm and wrist with contact geometry aligned to their visual meshes. Drive the joints with bounded effort and speed, record measured joint and pad motion, and check that an obstruction can stall closure. A dropped shirt, a double pickup and a wrist hitting the rim must all remain possible. Then validate the [proposed arm and workstation](../notes/basket-to-stack.md) for reach, self-collision and clearance across the basket, layout surface and stack. Compare drop, slip and pinch behavior with a few physical measurements before collecting robot training demonstrations at scale.

This paired rerun measures sensitivity to numerical settings for two small shirts of one design. It cannot establish real-world fidelity, transfer to hardware or generalization to fresh laundry.

## Reproduce on CPU

From the repository root, follow [the setup instructions](../tasks/laundry/README.md). Use fresh output directories for both schedules. The archived original results were reused for the comparison above.

```sh
py=results/laundry-cpu/bin/python
for n in 4 8 12; do
  "$py" -m tasks.laundry.preflight --seeds 0 1 2 3 4 11 13 \
    --settle-iterations "$n" --csv "results/drop-check-$n.csv"
done
for n in 4 8; do
  "$py" -m tasks.laundry.extract --controller both --split test \
    --settle-iterations "$n" --out "results/settle-$n"
done
"$py" -m tasks.laundry.report results/settle-8 --split test \
  --baseline results/settle-4 --csv results/settle-paired.csv
"$py" -m tasks.laundry.render results/settle-4/test/depth/nedo-drop-110.npz \
  results/settle-110.mp4 --compare-settling results/settle-8/test/depth/nedo-drop-110.npz --speed .5
```
