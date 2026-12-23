# A two-arm tabletop laundry research station

**Start here for the laundry project.** We want a person to put a basket of loose, dry laundry on the left of a table and come back to a folded stack on the right. Two lightweight arms secured to the table do the work. The person should not have to separate garments, lay them flat, or demonstrate each task.

**Current direction, 22 December 2026.** Build and evaluate the full workflow in simulation first. Use research hardware where it helps. Consumer pricing is optional. Use two I2RT YAM arms with Linear 4310 grippers and D405 wrist cameras. We have not selected hardware for purchase. The earlier UR10e concept is a large reference layout. The SO-101 arms belong to the separate LeHome competition. Neither constrains this design.

## One continuous load

```text
      LEFT                       CENTRE                        RIGHT
  ┌────────────┬───────────────────────────────────────┬──────────────┐
  │  Basket    │   Receive → spread → flatten → fold   │ Folded stack │
  │  remaining │           shared workspace            │ prior items  │
  │  laundry   │   regrasp or hand off as needed        │ stay in place│
  └────────────┴───────────────────────────────────────┴──────────────┘
                ↑ left mount                 ↑ right mount
        Repeat from the actual end state until the basket is empty.
```

| Stage | What success looks like | What must be allowed to go wrong |
|---|---|---|
| Load | Several separate garments settle under gravity in the basket. | Overlap, occlusion, tangled sleeves, cloth draped over the rim. |
| Extract | Exactly one complete garment leaves the basket and reaches the work area. | Empty pinch, double pickup, slip, trapped sleeve, wrist striking the rim. |
| Lay out | Both arms can expose the garment, lay it flat and release or regrasp it. | A rumpled heap, trapped layer or stretched shirt should fail the flatness check. |
| Fold | The intended panels line up and the fold holds after release. | A compact ball of fabric should fail even if its footprint is small. |
| Stack | The item stays folded and supported on the right, with earlier folds intact. | The bundle opens in transit or disturbs the stack. |
| Finish | Basket empty, work surface clear and each original garment accounted for once on the stack. | Lost items, accidental transfers and duplicates count against the episode. |

The table, all garments, velocities, contacts and accumulated stack persist through the episode. No attaching cloth to fingers, resetting between stages, automatic flattening, teleporting or deleting garments. Retries and handoffs are real actions. A tabletop pile is a useful second loading condition. The first complete test starts with a basket.

## Extraction benchmark

[Practice and evaluation guide](tasks/laundry/extraction/README.md) · [Controller brief](tasks/laundry/extraction/TASK.md)

The first coding-agent benchmark asks both YAM arms to remove exactly one of two loose shirts. A controller may use either or both arms. We score separation, grip through the rim crossing, and geometry separately. Only successful practice transfers supply demonstration candidates.

**Training export is paused.** The v1 practice pickup passed the task checks but the gripper reported only 0.045 N during a hold requiring 0.244 N. Keep the VBD task frozen for controller development. Use the [physics comparison](experiments/yam-fidelity/README.md) and [CPU validation suite](tasks/laundry/fidelity/README.md) before accepting any trajectory. MuJoCo still drives the arms in all station comparisons. The [2,000 Hz pad study](experiments/yam-fidelity/pads/README.md) reproduced single-layer force across meshes. The [cloth-on-cloth study](experiments/yam-fidelity/sheets/README.md) passed all 16 flat multilayer grips. Both station transfers still failed the hold-force audit. Test sewn folds and drape before scaling up.

## Why coding agents

Human demonstration time is scarce. We maintain the simulator, cameras, actuator interface, scoring, replay and data export. Coding agents can work independently on controllers, generate demonstrations and learn from failed attempts. A controller receives camera observations, proprioception and physically available feedback. Keep garment identities, mesh state and grading data private to the evaluator. Do not let policy edits change the test.

Record timestamped RGB-D views, measured joints and gripper state, commanded actions, contact feedback and stage outcomes. Retain failures for debugging. Export only clean training trajectories for later imitation learning and optional reinforcement learning. Keep practice, training and evaluation loads separate. Measure clean demonstrations per hour as well as success rate.

## Selected simulation hardware

The [dual YAM station](tasks/laundry/yam.py) uses the Menagerie Linear 4310 model with D405 wrist housings. The [CPU cameras](tasks/laundry/yam_camera.py) produce ideal RGB-D views from overhead and both wrists.

**First CPU checks.** A 27 cm lift cleared a 22 cm rim at all sampled poses. A 22 cm lift struck that rim. The [Newton VBD fixture](tasks/laundry/yam_vbd.py) stopped on a 30 mm gauge with both wrists fixed. See [measurements, limitations and next test](experiments/yam-station.md).

**Moving station.** [MuJoCo advances the arms](tasks/laundry/yam_motion.py) and [Newton VBD advances cloth](tasks/laundry/yam_cloth.py). A prepared two-shirt test moved just the upper shirt to the table. The measured hand load was 43% high even at 32 iterations. Treat the transfer clip (local `media/yam-two32.mp4`) as a development result. In a separate continuous towel trial (local `media/yam-place.mp4`), both arms spread and folded a towel before the right hand slid it toward the output bay. That fold remained too wide for the bay. A square fold (local `media/yam-square.mp4`) reduced the footprint to 243 × 228 mm. A loose two-shirt load (local `media/yam-raised100.mp4`) also yielded one controlled extraction after a release-height adjustment. In the first mixed-basket extraction (local `media/yam-workflow0.mp4`), the hand moved just the towel to the centre. The shirt and shorts stayed inside. The towel landed in a 139 mm tall heap. A first spreading attempt (local `media/yam-open0.mp4`) reduced that height to 76 mm. Separately, a prepared towel reached the bay (local `media/yam-tow19.mp4`) with 25 mm mean error between layers. A later mixed-load trial (local `media/yam-smooth.mp4`) reached 93% of flat area and 5.1 mm planar RMS error from the basket. Placing shorts on top of a towel (local `media/yam-stack0.mp4`) also worked in a separate test with both pieces already folded. A clean three-item folded stack remains open. See [the experiment record](experiments/yam-station.md) for limitations.

**Run the full simulator.** [34-second preview at 5×](media/yam-basket-to-bay-preview.mp4) · [Full-speed replay](media/yam-basket-to-bay.mp4) · [CPU setup and commands](tasks/laundry/README.md) · [Audit](experiments/yam-basket-to-bay.json)

The dual YAM controller extracted a towel, shorts and a shirt individually, attempted to spread and fold each, then moved each to the right. The towel slipped over the edge during the load. After recovery and two seconds with the hands off, all three were inside the output bay. The basket and centre were clear. All 172.22 seconds ran continuously without attaching, resetting or deleting garments.

**Folded-stack test failed.** Adjacent garments overlapped by only 34% and 24%. The shorts and shirt exceeded the per-item strain limit. Use this single seed with small patterns and ideal cameras to test controllers and evaluation. Exclude it from successful demonstrations.

The best verified table fold (local `media/yam-wide-fold.mp4`) on a separate branch had 22 mm mean towel layer error. All 18,760 frames passed the geometry audit. The cameras came within 1.5 mm of one another. The full run includes an earlier towel fold and does not inherit that score.

**Next build.** Preserve alignment through each lift and release. Validate contact forces and repeat on additional loads before approving training demonstrations. Keep the 160 × 70 cm footprint provisional until full-size garments fit.

### Independent precedent checked 22 December 2026

The earlier B601-DM candidate remains useful for comparison. An [independent two-arm garment project](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation) reports physical T-shirt grasping and spreading with exactly this model. Its December recordings show the fabric moving with the jaws. It does not establish complete folding or basket extraction. Borrow its check for actual garment motion alongside finger separation. [Dream Labs](https://dreamlabs.ai/research/dream-1/) also evaluated the B601-DM, and [LeRobot](https://huggingface.co/docs/lerobot/main/rebot_b601) supports both B601 variants.

For benchmark comparisons, [FabricBench](https://arxiv.org/html/2611.31577v1) and [ClothDojo](https://arxiv.org/html/2611.01190v1) use PiPER in simulation. [RoboFolDeX](https://arxiv.org/pdf/2609.10243) includes both PiPER and YAM in its real data. [Robocurve's RoboDojo-RC](https://github.com/robocurve/robodojo-rc) uses physical YAM arms, while [original RoboDojo](https://arxiv.org/html/2607.04434v1) uses ARX X5 in simulation. Treat each embodiment as a separate evaluation.

## Compact YAM layout

![Top view of a 160 by 70 cm table. Two YAM arms on rear mounts share the central region, with a shallow basket on the left and a stack on the right.](media/laundry-consumer-layout.svg)

**Two I2RT YAM arms.** Each weighs 5.02 kg including its gripper. The pair weighs about 10 kg before risers, cameras and power supplies. The [manufacturer](https://i2rt.com/products/yam-6-dof-arm) lists table clamps, a 95 mm gripper opening, a 2 kg nominal payload and a 750 mm maximum workspace range. The [MuJoCo model](https://github.com/google-deepmind/mujoco_menagerie/tree/main/i2rt_yam) includes the arm, actuators, gripper and an optional wrist camera. This makes it a practical reference for testing a compact appliance. A production design also has to meet cost, noise, pinch protection, stability, serviceability and household safety requirements. No prototype here has been qualified for home use.

| Design choice | First simulation assumption | What to check |
|---|---|---|
| Table | 160 × 70 cm, 88 cm clear width between side bays before accounting for mounts. Origin at tabletop centre. X increases right, Y away from the arm mounts, Z up. | Measure usable area after mounts and grippers. Check adult shirt sleeve span, corner overhang and space for regrasping. |
| Arms | Bases at (−35, −30, 18) and (+35, −30, 18) cm, facing +Y. Rigid risers fixed to the table. | Compare direct mounts and risers. Test clamp clearance, elbow paths, two-arm interference and simultaneous grasps. |
| Input | A shallow, tabletop basket in a 36 × 40 cm bay centred at (−62, −15) cm. Start with a low rim and vary depth. | Reach the last garment in the corners, clear the rim while carrying it, and check the wrist housing and camera against the walls. |
| Middle | Shared handoff near (0, −10, 16) cm. Low spreading motion over the table. | Check two distinct grip points, coverage and recovery. Both wrists cannot occupy the same point at the same time. |
| Output | Right arm places the folded bundle near (+62, −15) cm. First stack height check at 20 cm. | Check whether the fold survives one-arm placement and whether the stack stays stable as it grows. |
| Sensing | Overhead RGB-D and wrist views, measured joint positions, opening and contact feedback where available. | Visibility near the rim and during handoffs. A simulator collision force is not automatically a sensor the real robot supplies. |

### How far can the smaller arms reach?

The 75 cm headline range would overstate how far the hand can reach **while pointing straight down**. I checked static poses against the [YAM linear 4310 model](https://github.com/google-deepmind/mujoco_menagerie/blob/main/i2rt_yam/yam_linear_4310.xml). A straight-down grasp 4 cm above the table has an outer horizontal bound of about **53.6 cm** from each mount in this layout. At the table centreline (Y = 0) the two outer circles overlap by about 19 cm along X. The overlap widens nearer the mounts. These circles are optimistic bounds. Joint limits, the palm, table, basket and other arm can remove parts of them.

| Sample pad positions in cm | Static result |
|---|---|
| Basket centre and four points inset 5 cm from the bay edges, Z = 4 | Left arm reached all five individually. |
| Handoff at (0, −10, 16) | Either arm reached the point independently. |
| Spread at (±40, −10, 35) | Each arm reached its own side. This tests 80 cm of separation, without cloth or a motion between poses. |
| Fold at (±30, +8, 4) | Each arm reached its own side. |
| Stack at (+62, −15, 20) | Right arm reached the point. |
| Far table at (+25, +25, 4) | Neither reached it vertically. The nearer base is 55.9 cm away horizontally. |

The check uses the six joint transforms, limits and 134.7 mm grasp offset from the linked model. It solves for a downward wrist, leaves yaw free and verifies candidate poses by forward kinematics. For a quick independent check in metres, the radial upper bound at the 4 cm plane is `0.020 + 0.264 + hypot(0.245, 0.060)`. Keep all results provisional. [I2RT's November 2026 SDK update](https://github.com/i2rt-robotics/i2rt/releases/tag/v1.4.7) revises fingertip positions by 2.123 mm and updates the grasp frame. The station pins the Menagerie revision. Reconcile the SDK frames before hardware transfer.

### Other options reviewed

| Option | Why consider it | What changes |
|---|---|---|
| [AgileX PiPER](https://global.agilex.ai/products/piper-6-dof-robotic-arm) | 4.2 kg body, 626 mm reach and 1.5 kg rated payload. [Official arm and gripper descriptions](https://github.com/agilexrobotics/agx_arm_urdf/blob/main/README_EN.md). | Compare installed weight including the hand. Test reach before assuming the same table works. |
| [OpenArm V2](https://docs.openarm.dev/overview/whats-new-in-2.0/) | Seven joints per arm, replaceable fingers, in-hand camera and [a complete dual-arm model](https://github.com/enactic/openarm_mujoco/blob/master/v2/bimanual/bimanual.xml). | Strong candidate for experimenting with fingertip design. [LeRobot's December 2026 folding project](https://huggingface.co/blog/lerobot/robot-folding) used longer arms and modified jaws. Reconcile its CAD with the exact version simulated. |
| Two sliding grippers on an overhead frame | A purpose-built appliance could put motors on a fixed frame and move lightweight tools above the fabric. | Custom hardware and simulation. Check wrist rotation, clearance, access to the basket and whether two tools can cross or hand off freely. |

### Earlier two-arm range diagram

![Previous UR10e table and reach overlap at tabletop height and 110 cm above it.](media/laundry-reach-reference.svg)

The original industrial sketch used a 240 × 100 cm table, two UR10e arms 80 cm apart and an assumed 20 cm vertical tool. At table height the estimated horizontal radius was 131 cm per arm. At a 110 cm lift it fell to 80 cm. This is why a maximum reach specification alone cannot settle the design. The [earlier geometry study](notes/basket-to-stack.md) and [UR10e linkage plan](notes/laundry-workcell.md) remain available for comparison. Their dimensions, high lift and proposed compute budget are not consumer requirements.

## Evidence and next work

**Earlier cloth benchmark.** In the [two-shirt CPU benchmark](experiments/extraction-settling.md), eight NeDO iterations per step during the drop eliminated the initial strain failures on the same 20 loads. The guided controller put the upper shirt on the table 14 times, maintained control through release 12 times and passed all checks 10 times. These were two small synthetic shirts and prescribed moving boxes. They establish a cloth regression test. They do not establish robot performance. The earlier controller's 120 mm starting gap exceeds the YAM's 95 mm opening.

**Solver choice.** The fixed-wrist test uses Newton VBD. The moving station uses the source MuJoCo actuators and joint equality, coupled to VBD cloth. The [isolated linkage check](tasks/laundry/check_linkage.py) showed correct follower motion in VBD and a large error in the pinned NeDO build. This was an unloaded pair of joints. The YAM model uses an equality to couple the fingers. [VBD 1.8](https://github.com/newton-physics/newton/blob/v1.8.0/newton/_src/solvers/vbd/solver_vbd.py#L274-L280) handles a joint-owned follower constraint and ignores generic equality constraints and some motor limits. The moving model retains actuator force bounds. Validate velocity limits and measured contact forces before relying on demonstrations. Keep NeDO as a cloth baseline. See the [moving load checks](experiments/yam-station.md).

### Parallel work for agents

| Workstream | First deliverable | Evidence needed |
|---|---|---|
| Hardware and reach | Reproduce the compact station with the selected arm, mounting hardware, wrist, camera and gripper meshes. | Check full collision-free paths between basket, shared work area and growing stack. Compare one alternative if the proposed layout fails. |
| Gripper and cloth | One driven wrist with measured finger motion, physical contacts and interchangeable pads. | Empty close, obstruction on one side, then pinch, hold, slip and release with one layer and two garments. No hidden attachment. |
| Environment and scoring | Full-size garments, basket, table, stack and persistent state. Keep the small benchmark reproducible. | Score each stage independently. Include failure cases for double picks, partial drags, incomplete flattening and unstable stacks. |
| Controllers and data | Freeze a versioned observation and action API before comparing agent-written controllers. | Record clean demonstrations with replayable commands. Use fresh loads after each round of development. |

**First full milestone.** Complete a continuous three-item basket with a T-shirt, shorts and a towel, using the same state from first pickup to final stack. Then grow to five and ten mixed garments, varied fabrics and unseen shapes. A scripted feasibility run and an independent controller evaluation answer different questions. Keep their results separate.

**Where to start.** The [CPU task instructions](tasks/laundry/README.md), [benchmark CSV](experiments/extraction-settling-test.csv), successful replay (local `media/extraction-settling.mp4`) and failed replay (local `media/extraction-settling-slip.mp4`) are local. Keep the LeHome competition runnable. Use local CPU checks first. Alert the owner before launching any GPU job and give the purpose, cost ceiling and stop condition. No GPU budget has been authorized by this brief.
