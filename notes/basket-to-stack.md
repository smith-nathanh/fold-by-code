# A simulator for a full load of laundry

> **Earlier scope study.** Start with the [laundry project brief](../LAUNDRY.md). The industrial layout and cost scenarios below are historical proposals. They do not authorize GPU spending.

**Decision proposal.** Give the simulator its own development effort inside `fold-by-code`. Have a coding agent build the scene on an existing physics engine. A second, independent reviewer owns the tests. Freeze a version before giving a fresh agent the job of writing the control program. Leave the LeHome benchmark runnable and unchanged.

Start with **five engineering days and up to 40 GPU-hours** to test the hardest interaction. Can jaws pick one piece of cloth out of two, carry it over a rim, and release it cleanly? A video of a hand moving with cloth attached would leave that question unanswered.

## What the finished environment must do

A user puts a basket of loose, dry clothes on the left. Two arms remove one item, spread it on the middle surface, fold it, and put it on the right-hand stack. They repeat until the basket is empty. The basket, remaining laundry and stack stay live throughout. A garment dragged out accidentally, a sleeve trapped under the basket rim and a stack disturbed on the next pass all have consequences.

**First full episode.** Three items, including a short-sleeved T-shirt and shorts, drawn from multiple shapes. Use towels as a simple diagnostic. Start with the basket already docked. One stack is sufficient. Each successive item must start from the previous item's actual end state. The simulator must permit bad grasps, regrasping, failed folds and retries. No hidden resets, automatic straightening, attachment to fingertips, or teleporting completed items.

**Scale target.** Five and then ten mixed items, including long sleeves and trousers, full basket depth, varied fabric and held-out shapes. Use harder starts with an item hanging over the rim and garments partly inside one another. Socks, pairing, sorting by owner, inside-out correction, bedding, wet garments, moving the basket and real robot deployment are later extensions. These are proposed scope choices.

The simulator is ready when these interactions are physically possible, reproducible enough to compare policies, measurable and affordable to run. Solving the unseen-load challenge is a separate experiment. A scripted validation sequence can establish feasibility without counting as an agent result.

## Workstation to test

Use metres. The origin is the middle of the tabletop. The robot bases are on the negative Y side. Values below are starting geometry for a reach and collision sweep, not a hardware purchase recommendation.

| Element | Candidate dimensions or placement | Test before locking it |
|---|---|---|
| Station | 2.40 × 1.00 m overall, including two side bays. Clear center 1.40 × 1.00 m. | Fit actual garments at full size, including sleeve span. Measure hemlines over the edge. |
| Input | 0.50 × 0.60 m basket at (−0.95, −0.10). Smooth solid collision walls and rounded lip. Rim 0.10 m above table, bottom 0.20 m below it. | Check the last item at every corner. Compare a removable 0.10 m false floor with full depth. Check a normal basket sitting on the tabletop too. |
| Output | 0.50 m right bay centered at (+0.95, −0.10). Start with a flat pad. | Move a folded bundle without it opening. Repeat above a growing stack and check older items again. |
| Arms | Two UR10e models on adjustable mounts at (±0.40, −0.60, +0.25). Parallel jaws with replaceable pad geometry. | Test jaw thickness, stroke, force limits, friction and contact geometry. Check arm-to-arm, elbow-to-table and wrist-to-rim collisions along paths. |
| Sensing | Calibrated overhead RGB-D and two wrist RGB cameras. External side and overhead replay views for review only. | Check basket-bottom occlusion, tall lifts, camera blind spots and depth accuracy near edges. |

[UR specifies 1.30 m reach](https://www.universal-robots.com/manuals/EN/HTML/SW10_8/Content/prod-usr-man/complianceUR10e/H_g5_sections/appendix_g5/tech_spec_sheet.htm). [NVIDIA's UR10e and 2F-140 assembly example](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/robot_setup_tutorials/tutorial_import_assemble_manipulator.html) provides a reference for the first tool. Verify imported finger motion, mass, closed gap and collision surfaces in the chosen backend.

**Two useful constraints from the geometry.** Each side bay center is about 0.74 m horizontally from its near base and 1.44 m from the opposite base. With vertical tools the far arm should not be assumed to reach the center of the basket or stack. Check whether two hands can support a folded bundle at the inner edge of the output bay. If this fails, move the pad inward or test sliding mounts before investing in a controller.

For a vertical tool with an assumed 0.20 m flange-to-pinch distance, the wrist axis is about 0.317 m above the tips using [UR's nominal dimensions](https://www.universal-robots.com/articles/ur/application-installation/dh-parameters-for-calculations-of-kinematics-and-dynamics/). At a 0.30 m deep basket floor that leaves only 17 mm above the rim before wrist thickness. Lowering the entire basket helps transfer but leaves that clearance unchanged. Test a shallower liner and flared walls. At the other extreme, test tips 1.10 m above the work surface at (±0.65, −0.20) while a garment hangs freely. A reach calculation alone cannot establish clearance.

For a reproducible outer reach estimate, take tip height `z` relative to the tabletop and compute `h = z + 0.20 + 0.11655 − 0.25 − 0.1807`. With the wrist offset pointing outward, the maximum horizontal radius is approximately `hypot(sqrt((0.6127 + 0.57155)² − h²) + 0.11985, 0.17415)` metres when the square root is real. This gives 1.27 m at basket bottom, 1.31 m at table height and 0.80 m at the high lift. These bounds ignore inner dead zones, joint limits, singularities, wrist orientation constraints beyond vertical, obstacles and arm interference.

## What to borrow

| Starting point | Use | Limitation |
|---|---|---|
| [Newton VBD](https://newton-physics.github.io/newton/1.9.0/solvers/vbd.html) with [its tuning guide](https://newton-physics.github.io/newton/1.9.0/concepts/simulation_tuning_vbd.html) | First candidate for contact, cloth and robot joints. Explicitly enable cloth contact, check collision filters, substeps and contact capacities. | Excess contacts in a dense pile can be silently lost. Sweep resolution, friction and speed. Check cloth loads actually affect the fingers. |
| [RoboSimStudio](https://github.com/robosimstudio/robosimstudio) and [two-arm Newton example](https://github.com/kywind/cloth_sim) | Scene scripting, robot import, cameras and debugging. Try an existing demo before introducing our robot. | The [towel example](https://github.com/robosimstudio/robosimstudio/blob/main/examples/01_cloth/00_towel.py) uses one-way coupling. Record approximations and do not treat that as a force-limited grasp validation. |
| [GarmentPile](https://github.com/AlwaySleepy/Garment-Pile/blob/main/Env_Eval/basket.py) | Basket layout, pile setup, retrieval failures and visual quality reference. | Its grasp helper attaches cloth. Copying that shortcut changes the question. |
| [FabricBench](https://arxiv.org/html/2611.31577v1#S5) | Reproduce the principle of its pickup, hold and release comparison. Assess its modified Newton solver when available. | On one flat-shirt motion across 45 trials, only its custom solver passed all three phases. This result concerns the tested versions and settings. The [project's release notice](https://github.com/fabricbench/fabricbench.github.io/blob/main/index.html#L909) lists the software as forthcoming. |
| Existing LeHome setup | A comparison for single-garment grasps and camera tooling. Fallback experiment on pinned Isaac Sim 5.1 if needed. | [Its loader](https://github.com/IliaLarchenko/lehome-challenge/blob/5ea947ed83abf414180f4c503dbb31b9d6aa39f8/source/lehome/lehome/assets/object/Garment.py#L127-L205) allocates a separate particle system per item. [Cross-system particles cannot collide](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/particles/particles.html). A pile needs shared physics. [Newer Omni Physics removed that cloth API](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/dev_guide/deformables/deformable_migration.html). |

Pick **one** backend after the contact tests. If the first fails, save a small reproducible scene and try a second implementation on the same motions. Porting a cloth solver or building custom contact kernels requires a new estimate. Keep any attachment-assisted debug mode excluded from benchmark results.

## First week and decision criteria

1. **Day 1.** Pin a Linux GPU environment. Run a known example, then build an isolated two-finger fixture, a table and one cloth panel. Log transforms, actuator commands, measured aperture, contact forces where available, mesh positions, run time and peak memory. Save both normal and slow-motion views.
2. **Day 2.** Use one controlled exposed edge to test pinch, 15 cm lift, two-second hold, open and withdraw. Use a clean miss and an open-jaw pass as negative controls. A weak pinch should allow slip. Test a folded edge and a seamed T-shirt as well as a rectangular cloth. Check the fabric is supported by the table after release and no longer follows the retracting fingers.
3. **Day 3.** Drop two independently tracked textiles into contact and let them settle. Repeat the lift with one exposed edge, then move the jaws to a deliberate double pick. Check both slips and dragging. Disable inter-item collision in a diagnostic run to confirm the validator detects missing support. Keep the same materials in the positive and negative tests.
4. **Day 4.** Add a rounded basket wall and test carry, release and withdrawal over the rim. In parallel, check empty-basket and stack access with actual arm and hand collision geometry. Run at least one full-size garment test. Record any disagreement between the fixture and the actual gripper.
5. **Day 5.** Repeat on fixed variations and reserve new offsets for review. Compare one, two and five cloth objects. Measure cold startup, settling, headless stepping, camera capture, policy I/O and replay separately. Publish representative failures alongside successes and decide whether to continue.

**Proposed thresholds for continuing.** On an intentionally easy fixture, use five small placement offsets repeated three times. Require at least 12 of 15 clean lifts and releases for a single item and at least 12 of 15 clean separations for two items with an exposed upper edge. Reject a configuration that lets an open gripper carry cloth without support, traps cloth through a finger, or merges layers. Inspect all failures. This is a small test of mechanics, not a claim about random-pile success. A missed threshold calls for diagnosis of motion versus physics, as in [E003b](../experiments/E003b-why-the-pinch-fails.md).

If the rig passes but the arms fail to clear the basket, change the workstation. If contact only works with sticky grasps or pathological parameters, pause the build and compare solvers. If it runs too slowly, benchmark camera cadence, contact cost and mesh resolution separately. Re-run the contact tests after any speed change.

## Work needed after the first week

| Work package | Engineering days | Deliverable |
|---|---:|---|
| Initial contact experiment above | 5 | Reproducible fixture, physics comparison and decision |
| Full robot cell and assets | 5–10 | Two articulated arms, hand drives, collision sweep, cameras, simple basket and tabletop, validated cloth shapes |
| Loads, reset and replay | 5–10 | Seeded load generator, saved starts, stability checks, three-item persistent scenes |
| Evaluation and agent integration | 5–10 | Separate practice scenarios, private scoring, agent client, replay and regression suite |
| Full-cycle validation and hardening | 5–15 | Scripted or operator-assisted reference cycle, continuous three-item run, failure tests, load and throughput report |

**Planning range** is 25–50 engineering days, roughly 5–10 weeks for one experienced simulation engineer working with coding agents, assuming the contact test succeeds using available solvers and assets. A basic scene can be visible in a few days. These estimates cover a usable small-load simulator. They exclude time to solve the task autonomously, build a new solver, match physical hardware or train a VLA. Allow a further 2–6 engineering weeks for five-to-ten-item stress tests, more garment and material diversity, visual refinement and overnight reliability, then re-estimate using actual performance.

### Assets and believable behavior

- Start with a towel and full-size, two-sided garments with real openings and seams. Verify rights to modify and redistribute each source. Preserve distinct left and right sleeves, front and back panels, neckline, waist and leg topology. Check mass per area, stretch, bend, damping and cloth-on-cloth, cloth-on-table and jaw friction. Scaling a competition mesh alone does not calibrate its material.
- Use a simulation mesh for contacts and a bound visual mesh for detailed seams and textures. Check their alignment at edges and under a pinch. Use plain colors and a side view for diagnosis first. Add realistic lighting, woven appearance, camera noise and varied backgrounds after contact validation.
- Drop items from varied poses and heights with gravity and collisions active. Vary order, orientation, prior crumpling and release points. Compare sequential drops with dumping a loose group. Save the recipe and settled state, including velocities and solver state if supported. Validate support, mesh strain, separation, motion after settling and containment. Record rejected starts and reasons rather than silently keeping easy loads.
- Compare basic simulated drape, sliding angle, pinch slip and pile height with a handful of measurements or phone clips of real laundry. These are calibration checks, which require no human teleoperated folding dataset. Without them, label results as internal simulator performance.

### Evaluation and access

The simulator keeps garment identity and topology private. The control agent gets camera calibration, normal RGB/depth observations, joint and gripper feedback, and any configured physical sensors. Give it joint or Cartesian action sequences and a pause between observations. Keep high-frequency physics steps separate from the control and camera rates.

| Stage | What the independent scorer checks | Counterexample it must reject |
|---|---|---|
| Extract | One item fully exits the basket, the others remain inside and the selected garment reaches the work area | A second shirt trails behind the first or falls to the floor |
| Lay out | Garment rests in the work area, with reference-relative projected coverage, low self-overlap and exposed garment-specific features | A stretched panel covers a large area while a sleeve remains trapped |
| Fold | Required panels and landmarks align, footprint and layer order meet the chosen fold specification, shape persists after release | A compact ball or a fold held in place by the jaws |
| Stack | Item rests on the pad or previous item with sufficient support, within stack bounds, preserving this and all earlier folds | A correct fold that opens during transport, or a prior item pushed off |
| Empty basket | All original IDs appear exactly once in the final supported stack after settling, no loose items or human intervention | Items deleted, left in the basket, hidden under the work surface or counted twice |

Define reference folds and tolerances per category from accepted and deliberately bad examples. Include a review set of videos scored without policy identity. Record stage scores for diagnosis. The headline is whole loads completed, with garments correctly stacked per original load, elapsed simulated time, wall time, retries, dropped items and simulator failures reported alongside it. Include every trial in the denominator and flag invalid physics separately.

Use saved intermediate starts for independent practice. Test on held-out garment **shapes**, pile compositions, materials and seeds. Compare replay outcomes as well as coordinates. Our [Train variation probe](train-variation.md#what-the-first-simulator-check-showed) found that repeated resets can differ. Keep final evaluation as one uninterrupted rollout, with no privileged state in policy inputs.

### Where it fits in this repository

| Keep | Add or change for the new task only |
|---|---|
| Agent sandbox, revision tracking, experiment budgets, camera math, job scheduling and matched evaluations | A standalone scene builder and test runner under a proposed `tasks/laundry/`, isolated dependencies and versioned scene files |
| Paused observe, submit and reset interaction | A new simulator adapter. [The current observer](../scripts/sim-observer.py) wraps one LeHome object. [The bridge](../foldkit/bridge.py) expects 12 commands. Derive action dimensions, limits and units from the selected robot. |
| Practice versus frozen policy evaluation | New robot kinematics, frames and scene bounds, multi-object starts, metrics and prompts. [The existing kinematics](../foldkit/kinematics.py), [placement checks](../foldkit/placement.py) and [evaluation](../foldkit/eval_suite.py) are specific to the old station. |

Start with a standalone smoke command before touching shared code. The original `work.fold` policy can inform interface design but will not drive a different embodiment unchanged. A practical second task would expose separate extraction, flattening, folding and stacking starts plus one combined episode.

## Who does what

| Arrangement | Best use | Main risk |
|---|---|---|
| One agent creates the world and solves it | Fast exploration of a new layout | It can accidentally make the problem easier by changing friction, scoring or initial states. |
| Dedicated simulation effort, with agents writing code and independent checks | **Recommended.** A human chooses physical assumptions and reviews exceptions. A builder agent implements scenes and tests. An independent evaluator challenges them. A fresh control agent works against the frozen release. | Requires maintained tests, recorded versions and brief review when physics changes. |
| Specialist simulator team | Custom contact solver, physical calibration or persistent numerical problems | Higher engineering cost before we know which problem requires expertise. |

Keep the builder's code writable only during development. Freeze dependency versions, mesh checksums, solver settings, sensor model, action limits, time budgets, scoring and hidden starts. Only the controller workspace is writable during policy runs. Changes to the simulator create a new benchmark version and trigger reference replays. [RoboSimReady](https://arxiv.org/abs/2612.00957) offers a useful precedent for testing agent-built environments through physical interaction.

### A bounded test of whether the agent can build it itself

Give the builder a clean workspace, dependency documentation, a GPU runner, size and material ranges, the public fixture tests and access to rendered video, contact traces and profiler output. Assign the two-cloth experiment before writing any scene code ourselves. Give the reviewer separate offsets, an unseen material combination and the ability to rerun the serialized scene from a clean install.

The builder must deliver a locked environment, one command to reproduce each test, a structured result per attempt and a video of each failure type. Log human setup and intervention minutes separately from model calls and machine time. If the reviewer can reproduce the required interactions without hand edits, let the builder proceed to the full cell. If the implementation needs manual tuning, record which changes were necessary and give the next agent those tools. Bring in a specialist if both the nominal and fallback solvers fail the same simple contact experiment after ruling out asset, actuator and trajectory errors.

## Overnight capacity and cost

The local [E011 run](../experiments/E011-codex-local.md) recorded 73,168 steps over 13,465.6 seconds of trial time on one L4 in job 8. At [90 Hz](../TASK.md), that is 16.6 wall seconds per simulated second, including the policy and trial overhead. A different backend, mesh density, camera schedule and number of contacts will change this substantially.

For a planning example assume **60 simulated seconds per garment**, five garments per load and ten hours overnight on one worker. Let the measured slowdown include the amortized cost of loading, rendering and control. These are capacity scenarios, not expected success rates.

| Wall seconds per simulated second | Wall minutes per load | Complete attempts in 10 hours | GPU-hours for 100 loads |
|---:|---:|---:|---:|
| 3 | 15 | 40 | 25 |
| 10 | 50 | 12 | 83 |
| 16.6 | 83 | 7 | 138 |
| 30 | 150 | 4 | 250 |

Budget the pilot as one Linux NVIDIA GPU with 24–48 GB VRAM, verifying peak memory before scaling. At an illustrative all-in VM rate of $1–$3 per hour, a 40-hour cap is $40–$120 for compute. This is a planning assumption, not a provider quote. Add model calls, persistent storage and engineering separately. Stop idle workers. Save compact traces and sampled video first. Spend most policy search time on short stage trials, with periodic full-basket runs.

**End of week one decision.** Review a paired success and failure reel, raw probe results, camera and collision coverage, repeatability, cost per simulated minute and a recommendation to keep, tune or change the backend. That evidence determines whether the larger build is justified.
