# Dual YAM station · first CPU checks

[Run locally](../tasks/laundry/README.md#dual-i2rt-yam-station) · [Station brief](../LAUNDRY.md)

The [pinned Menagerie model](https://github.com/google-deepmind/mujoco_menagerie/tree/b0655057a9df2abe39ea7fc989914ba6f248301c/i2rt_yam) supplies both six-axis arms, Linear 4310 jaws, wrist cameras and collision proxies. MuJoCo compiles the nested frames. Visual meshes are more detailed than the collision geometry. Clamps, cables, garments and stack are absent.

## Can the open hand leave the basket?

The left grasp site descends to 4 cm above the tabletop in the basket centre, rises vertically, moves across the inner wall and descends toward the shared handoff. Both jaws have a 95 mm opening. The right arm stays parked. Each of five segments includes 101 samples with shared endpoints counted twice. The largest grasp-site position error was below 1 micrometre. Heights are relative to the table.

| Rim | Lift to 22 cm | Lift to 27 cm |
|---|---|---|
| 12 cm | Clear | Clear |
| 20 cm | Clear | Clear |
| 22 cm | Finger contact with inner wall | Clear |

These are sampled MuJoCo collision checks. They do not establish continuous clearance, feasible speeds, or clearance for hanging fabric. Use the lower lift and tall rim as a negative control.

## Do the jaws respond to an obstruction?

An initial free-joint VBD trial drifted at the wrist. The following test fixes the arm links at the basket pose and isolates the sliders. Newton receives compiled collision primitives and a 1:1 mimic constraint. One jaw is driven. The other follows. Each slider uses the carriage inertia with the small welded pad mass omitted. Gravity is off. The stationary gauge is centred at the grasp site.

| Gauge | Final pad gap | Difference in pad travel |
|---|---:|---:|
| Empty | 0.057 mm | <0.001 mm |
| 30 mm | 30.145 mm | 0.006 mm |

Newton 1.8 VBD ran 300 steps at 300 Hz with 12 iterations. The command closes at 75 mm/s per jaw until zero. The servo gains are 2000 N/m and 150 N·s/m. The 0.5 mm detection gap avoids excess broad-phase contacts. With default stiffness the gauge yielded a 28.91 mm gap. We selected 100,000 N/m for this rigid fixture and measured the table above. This is a numerical check with an assumed stiffness. It does not calibrate pad compliance or motor force.

Next, measure wrist tracking and jaw response during a lift under gravity, including an off-centre obstruction. Require a stable hold and release without attachment before generating cloth demonstrations. Keep the earlier shirt benchmark separate.

## Moving payload under gravity

Run `results/laundry-cpu/bin/python -m tasks.laundry.yam_motion`. The [moving station](../tasks/laundry/yam_motion.py) uses MuJoCo for articulated dynamics with the model's position actuators, force bounds and finger equality. A feedback controller adds velocity and residual gravity compensation. This bypasses the earlier free-joint VBD drift. It does not repair that solver path.

A freely moving 50 g box 30 mm wide starts 3 mm off centre on the basket floor. The left hand descends, closes, rises 20 cm, holds, lowers, opens and retracts over seven seconds. At 500 Hz the largest tracking error across both hands was 2.021 mm. The box centre remained above 23.5 cm during the hold, returned to 4 cm and stayed there as the hand withdrew. With the same arm motion and jaws open it stayed below 4.1 cm throughout. This is a rigid-body control test.

## Moving cloth under load

[Commands and contact exchange](../tasks/laundry/README.md#dynamic-yam-trials-and-replay) · Single shirt (local `media/yam-one32.mp4`) · Two shirts, early diagnostic (local `media/yam-two.mp4`)

The prepared fixture uses 32 × 24 cm two-panel shirts. The upper panel assembly starts with a gathered crease at a known position. The motion is a hand-authored feasibility test. The solver steps at 500 Hz. Each row uses eight VBD iterations for the initial 0.55 s, then the indicated number of iterations. There is no attachment constraint.

| Prepared load | Iterations | Lowest point during hold or carry above table | Peak 99th-percentile absolute edge strain | Mean hand load during still hold |
|---|---:|---:|---:|---:|
| One shirt | 8 | 72.7 mm | 10.0% | 1.894 N |
| One shirt | 32 | 86.0 mm | 8.6% | 0.285 N |
| Two shirts | 8 | 201.8 mm | 10.9% | 1.557 N |
| Two shirts | 32 | 217.6 mm | 8.5% | 0.346 N |

The expected downward load during the last 200 ms of the hold was 0.242 N, computed from the suspended mesh's mass and change in vertical momentum. Eight iterations materially overstate the force. At 32 iterations the one-shirt mismatch was still about 18% of the item's weight. Contact forces are diagnostic. These trials have no clearance for training export.

The 32-iteration transfer (local `media/yam-two32.mp4`) moved exactly one complete shirt to the table and left the lower one inside the basket. The first hand stayed within 3.27 mm of the commanded grasp site. During the carry the shirt cleared the rim by at least 97.6 mm and both jaws maintained opposing reactions. No rigid contacts, buffer saturation, box intrusion or mesh crossings were detected in 4,200 frames. The mean load was still 43% above the expected value during the 200 ms hold. This limits confidence in squeeze and slip predictions.

The earlier eight-iteration two-shirt run crossed a 120 mm rim with 81.8 mm clearance during the carry. The lower shirt stayed in the basket throughout. The upper shirt landed fully on the central table. Both jaws withdrew. Minimum opposing reaction during the carry was 4.58 N. Inspection at every physics step found zero arm contacts, no edge-face crossings, no reported self-contact buffer saturation and no intrusion into the box proxies. The scorer does not check capsule intrusion, coplanar overlap or substep crossings. These results alone cannot establish real-world performance.

## Two-arm layout fixture

Watch the sweep (local `media/yam-sweep32.mp4`). A 48 × 24 cm single-layer towel starts with two pleats. It settles under gravity on the central table independently of the shirt experiment. We compare corresponding material points to the flat rest pattern after removing planar translation and rotation. The comparison preserves scale.

| Trial | Final RMS error | Final height range | Peak 99th-percentile strain |
|---|---:|---:|---:|
| Pinch both ridges and lift, 8 iterations | 51.0 mm | 55.0 mm | 29.8% |
| Slide open hands to ±222 mm, 8 iterations | 7.2 mm | 13.8 mm | 2.0% |
| Slide open hands to ±234 mm, 32 iterations | <0.1 mm | <0.1 mm | 1.25% |

Before the sweep the RMS error was 46.4 mm. The last run changed both travel distance and solve budget. Both hands released, with zero rigid collisions, mesh crossings or sampled box intrusion. The near-perfect rest shape reflects an ideal elastic panel with no permanent wrinkles. The 14.6 N peak per-body reaction still needs validation against a physical pad. A real garment may retain wrinkles or slip.

## One continuous spread, fold and move

Watch both arms (local `media/yam-place.mp4`). Run `results/laundry-cpu/bin/python -m tasks.laundry.yam_place results/yam-place.npz --iterations 8`. Score with `yam_score results/yam-place.npz --towel` using the module invocation above.

Both hands spread the pleated towel, pinched the edge, lifted it and folded the near half over the far half. The right hand then pressed and slid the folded panel to the right. No resets, scripted fabric movement or attachment occurred in the 6,850 steps. Matching material points on the two halves were 8.1 mm apart in the table plane on average after folding and 7.7 mm apart after moving. The 95th percentile after moving was 17.6 mm. A planar comparison alone cannot establish a good fold. The final thickness range was 18.8 mm. The first attempt had a 51.6 mm mean alignment error. The improved run used a lower arc and an earlier release location.

The towel centre moved 44 cm right, but the full 48 cm width does not fit the 36 cm output bay. No stack was produced. The maximum 99th-percentile strain was 12.7%. There were no detected crossings, rigid contacts or box intrusion. The reported peak per-body force of 22.9 N and low iteration count make this a diagnostic. The initial towel was already on the work surface. Basket extraction was a separate experiment.

## Mixed drop

Inspect the initial drop (local `media/yam-mixed.mp4`). Run `results/laundry-cpu/bin/python -m tasks.laundry.yam_load results/yam-mixed.npz` and evaluate with `yam_score results/yam-mixed.npz --mixed`. The shirt, shorts and towel start vertically separated above the basket with seeded pleats and yaw. The shorts have three open boundary loops. All three garments fell into the basket, without edge-face crossings or detected box intrusion across all 400 frames. The 99th-percentile strain peaked at 10.5%. The largest vertex movement over the last 100 ms was 11 mm, so the cloth was still settling. This single seed tests initialization. Extraction of a mixed load and the full persistent workflow remain open.

## Depth policy on a loose load

Failure replay (local `media/yam-drop100.mp4`). On development seed 100 the overhead policy chose a point at (−674, −102, 32) mm with 95 mm opening. The two shirts were dropped independently. At three seconds one finger was unloaded while the opposite pad alone saw 15.7 N upward. The gripper ended up pressing the upper shirt against the load. It lost contact on ascent and neither item cleared the basket. The final score detected zero opposing load during transport. The 13.1 mm tracking error and 26.3 N peak body reaction are additional warnings. There were no mesh crossings or box intrusion. This is a development example, separate from the earlier prescribed-jaw benchmark. Exclude this seed from any held-out claims about the new policy.

A second pass at 49 mm with a 64 mm opening missed. Approaching across the visible edge (local `media/yam-edge100.mp4`) used the gradient in the overhead depth image, a 41 mm site target, 74 mm starting gap and 5 mm closing command. This pulled one entire shirt onto the central table, leaving the lower one inside. The shirt dragged over the exit with only 4.9 mm surface clearance at the wall. The gripper lost opposing contact at 8.088 s, ahead of the planned 9.2 s opening. All 5,300 samples were checked with no mesh crossings, box intrusion, arm collisions or buffer saturation. Peak 99th-percentile absolute strain was 9.55%. This is a successful separation with an uncontrolled release, unsuitable for demonstration export. All three attempts used the same seed and eight iterations.

The exit clearance calculation intersects each cloth triangle with the two vertical wall planes in X and includes vertices within the wall thickness. It reports the smallest sampled height minus the 120 mm rim. It is possible to clear the wall while one part of the shirt remains much lower in the basket.

### Controlled release on a loose load

Seed 101 replay (local `media/yam-edge101.mp4`) · Seed 100 with additional squeeze (local `media/yam-squeeze100.mp4`)

| Load and controller | Upper shirt on table, lower retained | Grip through opening | Exit clearance | Peak 99th-percentile strain | Geometry |
|---|---|---|---:|---:|---|
| 100, depth edge | Yes | No | 4.9 mm | 9.55% | Pass |
| 100, depth edge with tighter closure | Yes | Yes | 5.0 mm | 15.47% | Fail |
| 101, depth edge | Yes | Yes | 24.7 mm | 10.72% | Pass |

All used eight iterations and were evaluated at every step. The tighter grip on 100 exceeded the existing 15% strain limit during release. Seed 101 used the original edge policy unchanged. Opposing hand contact persisted until the scheduled opening. The entire shirt stayed above 141.9 mm during the hold and carry. The other shirt stayed inside the basket. No penetration into the box proxies, cloth crossings, rigid collisions or buffer overflow were detected. The vertical hand reaction during the hold averaged 1.017 N, compared with 0.245 N expected. Geometry and task success do not establish calibrated forces. None of these clips has been exported as training data. These are development runs, insufficient to estimate a success rate.

### Extract then spread in one episode

Prepared load, first sweep (local `media/yam-layout.mp4`). After transporting the shirt to the centre, the left arm released it and withdrew. Both arms swept outward across the sleeves. RMS planar correspondence error fell from 49.6 mm to 35.1 mm. The height range fell from 86.3 mm to 68.4 mm. The shirt remained rumpled. The motion used one continuous state for 6,500 steps and kept the other shirt in the basket. The prepared crease and low solver budget limit this trial to development.

### Higher release and a second sweep

Seed 100, higher release (local `media/yam-raised100.mp4`). With the tighter closure and a release command 160 mm above the table, opposing contact persisted until opening. The lower shirt remained inside. The upper shirt reached the table with 4.98 mm minimum rim clearance. The peak 99th-percentile strain fell from 15.47% to 9.55%. All 5,300 steps passed the geometry checks. Fabric stayed low enough that the suspended-load check was inapplicable. This controller revision was tuned on the same seed.

Prepared shirt, two sweeps (local `media/yam-layout2.mp4`). The revised first sweep reduced RMS error from 49.6 to 28.1 mm. The second pass reduced height range from 68.1 to 54.1 mm but increased RMS error to 30.3 mm. A smaller ridge is insufficient evidence of a flatter pattern. The trial also failed the geometry check with 15.94% peak 99th-percentile strain. The measured hold load was 1.557 N against an expected 0.242 N.

### Folding to fit the output area

Prepared towel, square fold (local `media/yam-square.mp4`). This starts with the 480 × 240 mm pleated panel oriented along the depth of the table. The spread reduced planar RMS error from 46.3 to 15.2 mm. The hands then folded the panel across the middle of its long dimension. After release the footprint was 243 × 228 mm. Matching corresponding vertices across the crease gave mean horizontal error 10.9 mm and 95th percentile error 27.7 mm. All 5,800 steps passed geometry checks with 5.78% peak 99th-percentile strain. This is an isolated, known-pose development trial at eight iterations. It does not test recognition, mixed-load layout or stacking.

### First extraction from the mixed basket

Replay the complete drop, pickup and release (local `media/yam-workflow0.mp4`). Development seed 0 used one live station for 10.8 seconds. Purple is the towel, orange the T-shirt and blue the shorts. The basket began with the towel above the two other pieces. After 0.8 s the policy used the overhead depth image to select a pinch. It carried one whole towel to the centre and released it. Both remaining items stayed completely inside the basket throughout the attempt. The two jaw reactions persisted until the opening command. The towel grazed the rim with just 4.90 mm minimum mesh clearance, roughly one particle radius. This is not a contact-free carry.

The offline audit checked all 5,400 frames at 500 Hz. It detected no mesh crossings, rigid collisions, box intrusion or buffer exhaustion. Peak 99th-percentile absolute edge strain was 12.02%. The towel ended in a 147 × 220 mm heap with 139 mm vertical extent. That is a successful separation and an unfinished layout. This single eight-iteration trial uses an ideal depth camera, deliberately ordered load and uncalibrated finger reactions. It does not establish a success rate or hardware readiness. No demonstration was exported.

For an uninterrupted reproduction run `yam_workflow results/yam-workflow0.npz --seed 0` and then `yam_audit results/yam-workflow0.npz` using the module commands in the [task notes](../tasks/laundry/README.md). The initial run predates integration checkpoints. Any exploration branching from that original file uses reconstructed velocities and omits the solver warm start. Rerun complete paths in one episode for confirmation.

**Higher carry.** On the same settled load, the higher path with a 380 mm lift retained both remaining items and held the towel until opening. It also passed all geometry checks with 10.50% peak 99th-percentile strain. The wall clearance was 4.99 mm, just 0.10 mm more than the first path. Both attempts skim the rim.

**Active layout.** First two-hand opening attempt (local `media/yam-open0.mp4`). This exploratory branch starts from the recorded first extraction, before integration checkpoints were available. Both hands parked to expose the work area. The overhead depth estimate put the heap centre at (36, −86) mm. A sweep reduced height range from 139.2 to 75.6 mm but the corresponding planar RMS error only fell from 149.3 to 136.5 mm. The towel stayed doubled over. All 8,175 frames passed the geometry checks. Treat this as a failed layout. Use `--spread` for an uninterrupted run.

### First folded towel inside the output bay

Watch the full prepared-towel trial (local `media/yam-tow19.mp4`). Spreading, folding, gripping the doubled edge, pulling and releasing took 20.7 simulated seconds in a single episode. Sliding with open jaws either left the towel nearly stationary or pulled its layers apart. The first crease pull left a corner 14 mm off the table. The revised pull ended at a commanded grasp location of (735, −190, 49) mm before opening. The cloth centre settled at (615, −152) mm. Every vertex remained inside the output area for the final 200 ms, with at least 13 mm to the boundary and zero reported hand contact. The 95th percentile layer error rose from 27.7 to 50.6 mm, with 25.1 mm mean error at the end. All 10,350 frames passed the geometry checks with 8.49% peak 99th-percentile strain. Peak reported contact was 23.6 N, still uncalibrated. The trial started from the prepared towel, and the output area was empty. Placement on top of earlier items is untested.

Use `yam_square results/yam-tow19.npz --tow` then `yam_score results/yam-tow19.npz --towel`. The gripper site target during closure was 16 mm. The handling policy uses fixed poses for this fixture.

### Force convergence on loose shirt 101

32-iteration transfer (local `media/yam-edge101-32.mp4`). At 32 iterations the full pickup, carry and release again passed separation and geometry checks. Minimum clearance increased from 24.7 to 50.6 mm compared with eight iterations. Grip persisted until commanded release, but the mean reaction still overestimated the vertical load by 29% of the shirt's weight.

To isolate solver error, replay 150 steps from 5.2 s with the original command held fixed. Compare mean vertical hand reaction during the final 100 steps to weight plus change in vertical momentum per second. This test requires a freely suspended item. Replay at the source setting reproduced every particle position. The other rows vary the solver only during the hold.

| Pickup iterations | Hold iterations | Expected N | Reported N | Absolute error / weight |
|---:|---:|---:|---:|---:|
| 8 | 8 | 0.245 | 1.017 | 319% |
| 8 | 64 | 0.239 | 0.257 | 7.18% |
| 32 | 32 | 0.242 | 0.312 | 29.0% |
| 32 | 64 | 0.242 | 0.254 | 4.92% |
| 32 | 128 | 0.242 | 0.244 | 0.73% |

Run `yam_hold results/yam-edge101-32.npz --iterations 64` to reproduce one row. The 8-to-64 switch changed a particle coordinate by up to 49.4 mm relative to the original hold. This demonstrates sensitivity to solver choice. A spot check after a cheap rollout cannot validate the entire trajectory. The result only tests aggregate vertical force for one shirt. Contact distribution, dynamic grasp stability, real fabric parameters and hardware remain unvalidated.

### Opposed grasp after the higher carry

With `yam_workflow --high --stretch`, the controller parked both arms, detected the towel from above and tried to pull its two sides apart. Planar RMS error increased from 131.2 mm after parking to 137.5 mm after the grasp. Peak 99th-percentile strain reached 16.93%, exceeding the 15% limit. The cloth shifted left and remained bunched. The next comparison starts before the towel lands, using `--drape` to move laterally during descent. `yam_branch` skips the earlier actions for exploratory runs only. It records the reconstructed-state flag in the output.

### From the basket to a mostly open towel

Watch the continuous drop, carry and two-hand layout (local `media/yam-skim_corner.mp4`). The new controller moves the left arm out of the overhead camera's line of sight, chooses a high point toward the basket exit and carries it to the right of centre. The towel trails behind. Once it lands, the left arm moves back to pin the flat end and the right arm uses a fresh depth image to pull the highest remaining corner outward. Both hands release. The T-shirt and shorts stay in the live simulation throughout. This is the same seed as the earlier centre pinch. The endpoint is still wrinkled.

The new coverage metric rasterizes each triangle on a 0.5 mm grid, counting overlapping fabric only once. Divide that area by the same garment's flat pattern footprint. A folded panel should cover about half its flat footprint. Pairwise error and height distinguish a clean fold from a heap of the same area.

| Seed 0 trial | Coverage | Planar RMS error | Height range |
|---|---:|---:|---:|
| Original centre pinch | 18% | 149 mm | 139 mm |
| Centre pinch, higher carry | 22% | 129 mm | 116 mm |
| Higher carry, draw the centre sideways while lowering | 30% | 137 mm | 78 mm |
| Draw sideways then pull two exposed ends | 50% | 79 mm | 57 mm |
| Pick nearer the end (local `media/yam-pull0-9.mp4`) | 69% | 58 mm | 73 mm |
| End pickup then hold one end and pull the corner | 78% | 25 mm | 51 mm |
| End pickup then grasp that corner 10 mm higher | 87% | 21 mm | 44 mm |

Both sideways draw trials branch from reconstructed integration state. The end pickup and corner trials use exact station checkpoints. The 87% run passed the full geometry audit at 500 Hz, including 10.50% peak 99th-percentile strain. The 4.91 mm exit clearance still indicates rim contact. The pick and corner locations use ideal overhead depth within tuned search areas. No policy reads garment identities or mesh coordinates. These experiments share one development load and do not measure generalization.

### Sewn garments and stacking

The first two-hand fixture on a pre-spread shirt or shorts overstretched the pinches. The shorts also registered forearm contact. A single grasp cleared the geometry checks on both patterns. The shorts ended with 28.8 mm mean corresponding layer error and 51.4 mm at the 95th percentile. The shirt had 28.9 mm mean error but 117.3 mm at the 95th percentile. Its sleeve remained out of alignment. The mean alone would obscure this failure.

Stack feasibility trial (local `media/yam-stack0.mp4`). For this isolated test the end shapes of the folded towel and shorts fixtures are initialized together at rest. The right gripper lifts and transfers the shorts, then opens and withdraws. Both pieces remained inside the bay, with 97.3% of the projected shorts over the towel and 35.6% within 8 mm of its top surface. No sampled layer inversion. Mean shorts layer error increased to 43.2 mm. The towel moved by up to 8.5 mm over the last 200 ms. All 4,800 frames passed geometry checks. Longer-term stability, cleaner folds and a third item remain untested. These separately initialized shapes cannot count as an end-to-end basket run.

### Flattening the near corner

Continuous 22.95 s mixed-load replay (local `media/yam-smooth.mp4`). After the shallower grasp, the left hand held the towel and the right hand swept the last ridge toward the near-right corner. The projected coverage rose to 93.1%, RMS planar error fell to 5.1 mm, 95th percentile error fell to 12.9 mm and height range fell to 19.1 mm. The towel shifted to the right, ending at (62, −58) mm. Pinching the corner again instead of sweeping yielded 91% coverage and 10.4 mm RMS error. All 11,475 frames of the sweep run passed the geometry checks. That includes the basket drop, extraction, carry, opening and flattening. The other two pieces remained in the basket. The layout is close to flat, with some wrinkles at the edges.

Reproduce with `yam_workflow results/yam-smooth.npz --pull --then anchor skim_corner smooth`. The search windows and final sweep are tuned to this development setup. The 93% figure measures fabric area on one example, not task success across loads.

### Folding after the basket extraction

On the same seed, the centre turn costs some flatness. The towel ends up at 81% coverage and 21 mm planar RMS error. The first fold from this pose lost the right corner. Rotating directly without the final smoothing pass also lost a corner, even though the resulting footprint was 47% of the flat pattern. A controller that estimates the two corners independently from overhead depth did better on an isolated version of the landed shape. The mixed rollouts below all include the preceding drop and extraction.

| Trial | Mean layer error | 95th percentile |
|---|---:|---:|
| Direct turn, near-edge fold | 56 mm | 128 mm |
| Centre turn, near-edge fold | 128 mm | 287 mm |
| Centre turn, separate corner estimates | 87 mm | 138 mm |
| Isolated towel with separate corner estimates | 25 mm | 36 mm |

In the last two trials the grasp targets matched. At four seconds into the fold, the left fingers still held a 13 mm opening in isolation and had closed to the commanded 5 mm in the full scene. The right fingers held about 13 mm in both trials. Isolated trials start a new solver and can change contact outcomes. They are useful for rejecting ideas cheaply, but never substitute their results for a mixed run.

The updated audit checks mesh intrusion into the arms' capsule colliders and reports gripper tracking, joint speeds, actuator load and joint range margins. On the 22.95 s smooth run the peak grasp-site tracking errors were 15.6 mm left and 14.6 mm right. Peak measured joint speed was 2.86 rad/s. There was no measured capsule intrusion. These are simulation measurements. Hardware speed limits and real gripper calibration remain open. Each stage also reports peak strain and its frame per garment. A scene-wide percentile can dilute a local problem with thousands of stationary fabric edges.

### Second garment exploration

With the towel still on the table, a separate trial lifted the exposed shorts while the shirt stayed in the basket. The first grasp slipped. Moving the grasp 5 mm inward and 2 mm lower and commanding full closure held the shorts through the hover. For a quick check of the remaining path, a separate fixture retained the suspended shorts and the arm integration state. The shorts landed with 84% coverage, 22.6 mm planar RMS error and 62 mm height range. Holding the trailing leg and sweeping the raised waistband improved those to 88%, 18.5 mm and 41 mm. This fixture excludes both other garments and cannot count as a second delivery.

### First delivery from the mixed basket

Watch the 48.8 s run (local `media/yam-center-bay.mp4`). The towel reached the right bay from the original drop. All of it was inside the bay, centred at (603, −162) mm. The shirt and shorts stayed in the basket. The release left 122 mm mean layer error and 282 mm at the 95th percentile. The output is badly folded. The right fingers maintained opposing force for just 3.5% of the narrow command during folding but 100% of it during transport. The full geometry check passed with 10.50% peak scene-wide p99 strain, no arm contacts, no detected cloth crossings and no detected box or capsule intrusion. Passing physical checks alone does not qualify a demonstration.

Inset grasp replay (local `media/yam-inset-fold.mp4`). Moving the left grasp inward 4 mm, away from the table edge 5 mm and lowering both hands 1 mm kept both grips engaged for the entire fold. Mean layer error fell to 21.5 mm and the 95th percentile to 39.4 mm. A ridge remained at the near right. **Rejected for wrist contact.** The unloaded arm test had 1.6 mm of clearance. Under load, the D405 housings touched in 322 frames with up to 0.23 mm of overlap. All 18,760 frames were checked. The audit now identifies both colliders and reports minimum camera gap on loaded poses.

### Two successive pickups without a reset

Watch the continuous minute (local `media/yam-second.mp4`). Continuing from the poor towel fold, the robot moved the shorts to the centre. The shirt stayed in the basket. All three original meshes remain in the scene. The shorts held opposing force of at least 4.91 N during the scored carry interval. Both pickups passed separation and grip checks. The towel stayed entirely in the output region but its layer alignment deteriorated to 132 mm mean error. The shorts landed at 70.4% coverage, 33.7 mm planar RMS error and 61 mm height range.

All 30,150 frames passed the original scene-wide geometry checks. The shorts' own p99 strain reached 15.18% at step 26,383, above the 15% threshold even though the scene-wide peak was only 10.50%. The audit preserves the original `geometry_ok` for comparison and also reports `item_strain_violations` and `per_item_geometry_ok`. This trajectory fails the latter. Neither flag tests fold quality. This run is useful for debugging and ineligible for clean demonstration export.

### Clearing both cameras

Watch the same basket through the two-hand fold (local `media/yam-wide-fold.mp4`). Staggering the grasp locations left 220 frames of wrist-camera contact. Moving each grasp 2 mm farther out from the inset version and raising both targets 1 mm cleared the camera housings by a minimum of 1.50 mm under load. Both hands held throughout the fold. After release, mean layer error was 21.5 mm, p95 error was 38.9 mm and the height range was 48.5 mm. The towel covered 42.4% of its flat pattern, with a wrinkle on the right. All 18,760 frames passed the geometry checks. The highest individual garment p99 strain was 13.89% during smoothing and 12.81% during folding. This is a single small towel on development seed 0 at eight solver iterations. The narrow clearance needs margin testing, and this endpoint is still on the table.

Reproduce with `yam_workflow results/yam-wide-fold.npz --pull --then anchor skim_corner smooth center_turn fold_ready wide_corners` using the CPU setup in the [task guide](../tasks/laundry/README.md).

### Reaching the bottom of the basket

Full 97.18 s replay (local `media/yam-third.mp4`). One history now contains all three pickups. The two-arm pull exposed 75% of the shorts, the left arm folded the side over and the right arm lifted them toward the towel. The first two deliveries end with a visible overhang (local `media/yam-double.mp4`). The shorts slipped before the intended release and stayed partly on the towel. The towel moved 25 mm beyond the near table edge. Increasing the carry height from 205 to 270 mm still left about 30 mm overhanging. Neither placement qualifies as a stack.

In the first continuation, the left hand took the last shirt by the sleeve. The shirt reached the work area and the basket was empty. The controller sustained opposing forces on every scored extraction, with minima of 5.41 N, 4.91 N and 3.65 N respectively. The third transfer fails the previous-item check because the towel was already out of bounds. No rigid collisions, detected cloth crossings or measured intrusions into rigid colliders in 48,590 frames. Peak scene-wide p99 strain was 13.52%. The shorts exceeded the individual strain limit during pickup, spreading, folding and placement, with a peak of 23.66% during placement. This is a failure trace. All work was on one seed with eight solver iterations.

The shirt arrived at 39.6% coverage, 71.6 mm RMS planar error and 98 mm height range. Pulling the high neckline toward the far edge improved this to 73.9%, 29.1 mm and 73 mm. The isolated version of the same test produced 97% coverage, demonstrating why the score needs to come from the live load.

### First continuous run through all stages

30-second preview at 5× (local `media/yam-full-preview.mp4`) · Full-speed replay (local `media/yam-squared.mp4`) · [Frame audit and stage measurements](yam-full-load.json) · [CPU commands](../tasks/laundry/README.md)

**Outcome.** The basket emptied and the shared work area cleared. All three original meshes reached the right side. The result failed the folded-stack test. The arms made real contact with the garments throughout the task. Each continuation retained the entire recorded history and integration state. No item was reset, attached, replaced or deleted.

| Simulation time | What happened |
|---:|---|
| 0.80 s | Three small patterns settled into the basket. |
| 22.95 s | The towel reached 93% flat coverage. |
| 48.80 s | The poorly folded towel arrived on the right with 122 mm mean layer error. |
| 60.30 s | The shorts arrived in the middle. |
| 85.68 s | The shorts landed partly on the towel. Its edge moved past the table. |
| 97.18 s | The shirt reached the work surface and the basket was empty. |
| 104.93 s | Pulling the neckline increased shirt coverage from 40% to 74%. |
| 113.38 s | Folding the shirt brought corresponding points within 39 mm on average. |
| 137.46 s | After two towel adjustments, the right hand delivered the shirt. Its layer error rose to 112 mm. |
| 150.71 s | Following two more adjustments and two seconds of hands-off settling, the shirt stayed inside. The shorts extended 10 mm outside the bay and the towel extended 28 mm beyond the table. |

Final mean layer errors were 114 mm for the shirt, 100 mm for the shorts and 174 mm for the towel. Peak movement of each garment was less than 1 mm in the last 200 ms. A stationary pile can still be a poor stack.

All 75,355 ticks were checked. No detected inter-garment crossings, self-crossings, rigid collisions or box or capsule intrusions. The peak scene-wide p99 strain was 13.52%. Individual peaks reached 23.66% in the shorts and 19.26% in the shirt. The per-item test blocks this run. It also fails retention of earlier placements. A fully audited failure can test the simulator and evaluator, but must not become a demonstration of successful folding.

The earlier, better `wide_corners` towel fold was a different trajectory. No frame from that branch was inserted into this replay. The controller uses ideal RGB-D views at stage boundaries and is tuned to one order, size and seed. The single-seed results, solver force residuals and narrow clearances are reasons to keep hardware and training claims separate from this simulation result.

### Recovery into the output bay

[34-second preview at 5×](../media/yam-basket-to-bay-preview.mp4) · [Full replay](../media/yam-basket-to-bay.mp4) · [Frame audit](yam-basket-to-bay.json) · [Run with --full --rolling](../tasks/laundry/README.md)

On seed 0 the controller continued from the same three deliveries. It adjusted the pile at the table edge, released it and waited two seconds. At 172.22 s the basket and central workspace were empty and all three garments were inside the bay. The towel had already moved outside during the load, so the earlier placement retention check still fails. Resuming the last checkpoint reproduced the final recording byte for byte.

| Final measurement | Towel | Shorts | Shirt |
|---|---:|---:|---:|
| Mean distance between paired fold points | 177 mm | 108 mm | 118 mm |
| Overlap with garment below | — | 34.5% | 24.3% |
| Maximum motion in last 200 ms | 1.23 mm | 0.92 mm | 0.80 mm |

The audit checked all 86,110 physics steps at 500 Hz. It detected no rigid collisions, cloth crossings or penetrations. Minimum clearance between wrist cameras was 13.72 mm. The scene-wide peak p99 strain of 13.52% hid individual peaks of 23.66% for shorts and 18.50% for the shirt. Both exceed the 15% limit.

**Disposition.** The placement recovery worked. Fold alignment, stack overlap, placement retention and per-garment strain remain failures. Keep the recording as a regression case. One scripted load with ideal cameras, small synthetic patterns and eight solver iterations cannot establish reliability on unseen loads or physical hardware.
