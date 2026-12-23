# First articulated laundry station

> **Historical industrial reference.** The [laundry project brief](../LAUNDRY.md) supersedes this hardware selection and table size. Keep the geometry and linkage checks here for comparison.

**Decision for simulation, 22 December 2026.** Start with two Universal Robots UR10e arms on fixed mounts. Fit each wrist with a Robotiq 2F-140 in parallel mode. Start with the flat overmolded pads, then compare silicone on the same loads. Build the left wrist and basket first. Keep the two-arm layout in the scene from the outset. No hardware purchase is implied.

The [original station proposal](basket-to-stack.md) sets the overall dimensions. This note specifies the first hardware, engine and validation sequence. Keep the [two-block experiment](../experiments/extraction-settling.md) intact as a cloth regression test. Its 10/20 clean transfers are specific to the original gripper and two small shirts.

## Why this combination

| Candidate | Evidence we can build on | Decision |
|---|---|---|
| UR10e and 2F-140 | NVIDIA ships the [assembled robot](https://docs.isaacsim.omniverse.nvidia.com/6.1.0/robot_setup_tutorials/tutorial_import_assemble_manipulator.html) and [opening, tracking and pick-and-place examples](https://docs.isaacsim.omniverse.nvidia.com/6.1.0/robot_setup_tutorials/tutorial_pickplace_example.html) in Isaac Sim 6.1. [Robotiq](https://github.com/robotiq/isaacsim_assets) supplies separate linkage and fingertip variants. | First choice. The opening accommodates our current 120 mm approach. We can compare actual pad shapes and validate against an independent reference. |
| Bimanual OpenArm V2 | [Enactic's dual-arm MuJoCo model](https://github.com/enactic/openarm_mujoco/blob/master/v2/bimanual/bimanual.xml) includes actuator definitions. [LeRobot's December 2026 folding project](https://huggingface.co/blog/lerobot/robot-folding) used a modified OpenArm with longer upper arms and different jaws. They released [the changes as CAD](https://huggingface.co/datasets/lerobot/openarms-hardware-modifications). | Compact alternative if station size or eventual hardware cost dominates. Verify the revision and reconcile the CAD with the simulated model. The stock scene cannot stand in for that experiment. |
| Shorter arm and 2F-85 | Robotiq supplies both sizes in the same ecosystem. The smaller tool would require changing the approach opening. | Defer. It gives up reach and aperture without removing the need to validate the linkage. |

The closest recent physical precedent used a **UR10** with a 2F-140, custom high-friction fingertips and a contact sensor. Its input was a tabletop pile. The reported 95% concerned color sorting. It gives us a reason to test fingertip variants and contact feedback, with no prediction of our deep-basket success rate. [Gagey, Prudhomme and Grossard, ICINCO 2026](https://www.scitepress.org/publishedPapers/2026/152209/pdf/index.html).

## The physical model

Use the [UR arm description](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description/blob/rolling/CHANGELOG.rst) and [Robotiq finger Xacro](https://github.com/robotiq/robotiq-ros/blob/main/grippers/robotiq_description/urdf/robotiq_2f_140.xacro) for a local URDF import. Expand the macros offline, resolve mesh URIs, prefix left and right links, and record the exact source revisions, units, mesh hashes, license notices and fixed flange transforms in an asset manifest. Use one physical joint driver and five linked revolute followers per gripper. The parallel mechanism is an approximation to the adaptive gripper. Recreate the palm, housing, knuckles, pad faces and wrist in collision geometry. Check their alignment with the visual meshes through the entire stroke.

The NVIDIA packaged example is a reference for assembly, rotation axes and tool motion. Robotiq's alternative [Newton USD assets](https://github.com/robotiq/isaacsim_assets/blob/main/grippers/GRIPPER_SIMULATION_GUIDE.md#5-using-isaac-with-newton-and-why-its-better-for-the-compliant-variant) use MuJoCo-Warp constraints and contact settings. They require separate validation in our standalone solver. The current CPU environment lacks the USD bindings. No vendor assets are vendored here.

**Use Newton VBD 1.8 for the first coupled test.** Its [source](https://github.com/newton-physics/newton/blob/v1.8.0/newton/_src/solvers/vbd/solver_vbd.py#L274-L280) documents joint-owned mimic support and limitations on drive limits and equalities. Apply explicit effort and speed limits in the actuator model, validate measured velocity, and let contacts arrest motion. Do not set actual poses on each step. Keep NeDO in the cloth comparison. Re-evaluate the solver if VBD's cloth behavior fails the same contact tests. Do not splice two independent worlds together at grasp time.

## Measured locally

Run from the repository root with the [CPU environment](../tasks/laundry/README.md).

```sh
py=results/laundry-cpu/bin/python
"$py" -m tasks.laundry.check_linkage
"$py" -m tasks.laundry.workcell --gap-mm 120
"$py" -m tasks.laundry.workcell --gap-mm 12
"$py" -m tasks.laundry.workcell --gap-mm 12 --adapter-mm 50
"$py" -m unittest discover -s tests -p 'test_laundry*.py'
```

The [linkage check](../tasks/laundry/check_linkage.py) drives one of two mirrored joints with a fixed mount, no gravity and no cloth. It reads actual body poses after 150 steps at 300 Hz and eight iterations per step. The measurements below use Newton 1.8.0, Warp 1.19.0 and the [pinned NeDO revision](../tasks/laundry/setup-cpu.sh).

| Motion | Target | VBD driver / follower | NeDO driver / follower |
|---|---:|---:|---:|
| Rotation | 0.350 rad | 0.350 / 0.350 | 0.462 / 0.007 |
| Translation | 20 mm | 20.00 / 20.00 | 20.00 / 2.91 |

This is evidence about the specific linked joints tested. The full gripper still has to pass an asymmetric obstruction test with load on only one finger. A pretty render or a successful empty close cannot establish that.

The [static reach check](../tasks/laundry/workcell.py) combines [nominal UR10e kinematics](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description/blob/rolling/config/ur10e/default_kinematics.yaml) with the parallel gripper's pad transforms. The flange-to-pad distance grows from **184.9 mm at 120 mm opening to 202.4 mm at 12 mm** assuming a flush mount. Closing the gripper at a fixed wrist advances the pads by about 17.5 mm. A controller that ignores this can press into the shirt or floor. Resolve the adapter length, jaw axes and actual pad dimensions on import.

The table is 2.4 × 1.0 m with a 1.4 m folding area and bases at (±0.40, −0.60, +0.25) m. The left basket is 0.50 × 0.60 m and 0.30 m deep. The 13 targets use table-centred coordinates with Z up. The results agreed at both tested gaps. [Tests](../tests/test_laundry_workcell.py) check the angles by forward kinematics. Each check allows free wrist yaw. The model has no collision shapes or motion plans yet.

- **Extract.** The left arm can put the pad midpoint at the basket centre and four points inset 5 cm from the walls, 4 cm above the floor. Check palm and wrist clearance before trusting those edge targets. Test a removable 10 cm liner if needed.
- **Spread and fold.** Both arms can individually reach the central handoff and each of two folding points. Each can reach its own high spread point at 1.10 m above the table. Use distinct grasps for simultaneous motion.
- **Stack.** The right arm reaches the stack centre at x = 0.95 m and z = 0.50 m. The left arm cannot reach even x = 0.80 m there. Both reach x = 0.70 m. Try right-arm placement after central support, or move the stack inward if the bundle needs both hands.

## Build sequence and acceptance tests

| Step | What to build | Evidence to advance |
|---|---|---|
| 1. One wrist | Mount and drive the 2F-140 with the real link transforms, flat pads and finite motor limits. Render the meshes with collision outlines. | Sweep the opening and compare pad positions to the independent linkage calculation. Obstruct one pad, verify closure stalls, log reactions and release. |
| 2. One live cloth world | Couple the wrist, table, rim, cloth and other garments through the same solver. Remove the current assumption that body IDs 0 and 1 are the jaws. Record actual per-link transforms and contact loads. | Test a single layer, doubled fabric and two different shirts. Require slip, failed pickups and natural release to be possible. Compare the two pads on identical starts. Use simple physical drop and slip measurements when available. |
| 3. Two articulated arms | Add full link collisions, joint-space trajectories, overhead RGB-D and calibrated wrist cameras. Check paths to the basket floor, raised spread, handoff and stack. | Reject rim strikes, elbow interference, blocked views, joint-limit violations and unachievable timing. Re-run the same 20 extraction seeds as a regression on the small fixture first. Score the larger station separately. |
| 4. Continuous workflow | Drop full-scale mixed garments. Extract one, lay it out, flatten, fold, stack and repeat until empty. Preserve velocities, cloth contact history, remaining garments and stack through all actions. | A three-item reference run must preserve garment identities and prior folds. Score exactly one exit, retained neighbors, coverage and overlap, fold alignment, stack stability and final inventory. Reject a dragged sleeve and a ball of fabric. |
| 5. Agent and demonstration interface | Infrastructure owns reset, cameras, actuator control, scoring and export. Agents issue timed wrist or joint targets, gripper commands and recovery actions. Separate private mesh and garment IDs from observations. | Save time-aligned images, proprioception, commands, measured motion, contact feedback and stage events. Replay a failure and a clean run. Export only clean training episodes. Reserve fresh mixed loads for evaluation. |

Keep the first three checks local where possible. Before any paid GPU run, report the purpose, instance, stop condition and cost ceiling to the owner. No GPU launch is part of this design.
