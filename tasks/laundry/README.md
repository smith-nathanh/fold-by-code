# Laundry simulation

## Dual YAM extraction benchmark

[CPU cloth validation](fidelity/README.md) · [Solver comparison](../../experiments/yam-fidelity/README.md)

The benchmark is for controller development. Training export requires an independent physics review. No capture currently qualifies.

[Run the benchmark and local Codex harness](extraction/README.md) for
100 practice loads and 20 held-out two-shirt loads. The [controller
contract](extraction/TASK.md) describes observations and motion limits.

## Dual YAM basket-to-stack trial

[Watch the 5× preview](../../media/yam-basket-to-bay-preview.mp4) · [Full replay](../../media/yam-basket-to-bay.mp4) · [Audit](../../experiments/yam-basket-to-bay.json) · [Project brief](../../LAUNDRY.md)

The scripted controller on seed 0 emptied the basket and recovered all three
small garments into the bay. Earlier placements shifted during later actions.
The final pile failed the fold and stack checks. The shorts and shirt also
exceeded the strain limit. Use this as a regression case and exclude it from
successful training demonstrations.

Run from the root of `fold-by-code`. On a fresh machine install the CPU
dependencies and YAM assets first with `sh tasks/laundry/setup-cpu.sh`
and `sh tasks/laundry/setup-yam.sh`. Rendering requires FFmpeg. A full trial
takes hours on a laptop. The final recording is about 1 GB. Choose a new
path for each run.

```sh
export CUDA_VISIBLE_DEVICES=""
py=results/laundry-cpu/bin/python
run=results/my-yam-load
"$py" -m tasks.laundry.yam_workflow "$run.npz" --full --rolling
"$py" -m tasks.laundry.yam_audit "$run.npz" --workers 4 >"$run.json"
"$py" -m tasks.laundry.yam_render "$run.npz" "$run.mp4"
```

With `--rolling`, each completed stage updates the output atomically.
The first checkpoint appears after the first extraction. Allow space for
both the old and new file during replacement. After an interruption, use
the following command once the old process has stopped.

```sh
"$py" -m tasks.laundry.yam_workflow "$run.npz" --full --rolling --resume "$run.npz"
```

Use `--checkpoints DIRECTORY` instead of `--rolling` to keep every branch
point. This can consume tens of GB. The runner checks stage names on
`--full --resume`. Keep the code revision and assets unchanged for exact
replay. To test an alternate controller, pass `--resume SOURCE --then STAGE`
and a different output name. Do not resume from an isolated diagnostic.

### Writing a controller

The station and solver live in [yam_cloth.py](yam_cloth.py), the stage
sequence in [yam_workflow.py](yam_workflow.py) and the current controllers
in [yam_policy.py](yam_policy.py) and [yam_second.py](yam_second.py).
Register an observation-to-motion function in `STAGES`. Its input contains
time, three RGB-D cameras, measured joint positions and velocities, and
the last command. It returns a sequence of durations in seconds and 2 × 5
target arrays. Each row gives world XYZ in metres, jaw opening in metres
and wrist joint angle in radians, left arm first. Only stage boundaries
refresh the policy view. The simulator interpolates targets and advances
the coupled physics every 2 ms. Keep private geometry, garment IDs and
scores outside the policy.

[The audit](yam_audit.py) reports individual pickup outcomes, grip histories,
overhang, stack support, layer alignment and contact errors. Compare
`each_landed_once`, `all_in_bay` and `per_item_geometry_ok` separately.
The first only counts items moved to the work area. The second checks
locations. Neither certifies a folded stack. A preview with `--stride`
greater than 1 cannot certify geometry. See the [experiment record](../../experiments/yam-station.md)
for limitations and per-stage results.

## Earlier extraction benchmark

Start with the [laundry project brief](../../LAUNDRY.md). The [earlier industrial reference](../../notes/laundry-workcell.md) describes the UR10e and 2F-140 model. Run `python -m tasks.laundry.workcell` for its static reach or `results/laundry-cpu/bin/python -m tasks.laundry.check_linkage` for the isolated solver check. The extraction benchmark below still uses simplified jaws.

This is the CPU task for a basket on the left and a work surface on the right. It runs separately from the LeHome environment. Start in the repository root. Install once with `sh tasks/laundry/setup-cpu.sh` if the environment is missing. The setup script pins Newton, Warp, PyTorch and the NeDO source archive.

## Try a controller

```sh
py=results/laundry-cpu/bin/python
root=results/my-extraction-run
"$py" -m tasks.laundry.extract --out "$root" --split practice --controller both --seeds 0
"$py" -m tasks.laundry.render "$root/practice/fixed/nedo-drop-0.npz" practice.mp4 \
    --compare-controller "$root/practice/depth/nedo-drop-0.npz" --speed .5
"$py" -m unittest discover -s tests -p 'test_laundry*.py'
```

FFmpeg is used for rendering. The physics and camera run locally on CPU. Use a new output directory for each version. The runner refuses to overwrite an episode. Each seed gets one attempt per controller. Missing frames, solver failures and failures of the contact checks cannot earn credit.

The extraction runner and drop check use eight NeDO iterations per 300 Hz step through the observation at 0.60 s, then four for extraction. Pass `--settle-iterations 4` to either command to reproduce the original schedule. The standalone solver experiment keeps four throughout. See the [matched rerun](../../experiments/extraction-settling.md) for the effects on impact and grip.

## Who changes what

The first reference policy is [depth.py](depth.py). Its entry point is `choose(obs) -> Pick`. At 0.60 s the runner supplies the visible overhead RGB and depth image, jaw positions and summed reaction force per jaw. The controller gets no seed, garment IDs, particle positions, per-item force arrays or score. The reference uses depth only to select a grip. It requests a target force from the gripper during closure and transport.

[control.py](control.py) defines the task's current action space. The caller specifies a horizontal pick location, fingertip height, minimum gap, release height, optional upward travel during closure and desired pinch force. Distances are metres and forces are newtons. This interface implements one pick and transfer. The regulator updates the gap at 300 Hz using the preceding force reading. The requested force is a target. The simulated reaction can exceed it. The fingers are still kinematic.

The maintained environment owns [the scene](scene.py), [simulation](experiment.py), [camera](camera.py), [motion constraints](control.py), [scoring](score.py), [geometry checks](intersections.py), [recording](demos.py) and [reports](report.py). To test another policy, add a callable to `CONTROLLERS` in [extract.py](extract.py) and give it a distinct name. For a blind comparison, keep the evaluator and test artifacts outside the policy author's workspace. The in-process Python API separates inputs by convention. It provides no security sandbox.

## Collect and evaluate

| Split | Seeds | Purpose |
|---|---|---|
| practice | 0–4 | Inspect captures, develop and tune |
| train | 5–14 | Generate demonstrations with the frozen controller |
| test | 100–119 | Compare the frozen controller with the fixed pinch |

The seed sets are public. Once outcomes inform a change, reserve fresh loads for the next generalization test. Use `--seeds` to run a subset. With no list, each command below runs its entire split sequentially.

```sh
"$py" -m tasks.laundry.extract --out "$root" --split train
"$py" -m tasks.laundry.extract --out "$root" --split test --controller both
"$py" -m tasks.laundry.report "$root" --split test --csv "$root/test.csv"
"$py" -m tasks.laundry.report "$root" --split train --csv "$root/train.csv"
```

The report checks completeness and verifies that each successful simulation pair shares the exact same garments, geometry, timing and state history through the observation. A simulated miss counts as a completed simulation. A solver error stays in the denominator and has no matched replay. The report compares the two built-in controllers on test and summarizes the reference controller on train or practice. Debug captures and JSON reports stay under `<root>/<split>/<controller>/`. Each report includes the local source hashes, package versions and outcome.

Only clean training episodes go to `<root>/demos/`. See [the schema](demos.py) for units and field names. These files use two ideal orthographic RGB-D views and per-jaw feedback. There are 36 observations at 10 Hz from 0.4 through 3.9 s. Each nonterminal observation is paired with the next 30 absolute jaw targets at 300 Hz. The stored actions include the controller's responses to force changes within the chunk. A future 10 Hz student would need the lower-level regulator or a faster feedback path to reproduce those corrections. Treat the seed and controller name as metadata.

```python
import numpy as np

with np.load("results/my-extraction-run/demos/depth-5.npz") as episode:
    i = int(episode["decision_index"])
    rgb = episode["basket_rgb"][i]
    depth_m = episode["basket_depth_m"][i]
    next_targets_m = episode["target_jaw_centers_m"][i]  # (30, 2, 3)
```

The [original paired solver study](../../experiments/basket-extraction.md) remains runnable with `python -m tasks.laundry.experiment`. The simulator can keep multiple garments live through longer jaw trajectories. Layout, folding and stacking will require additional actions and success checks.

## Check a drop before running a controller

The original score covers the entire episode. A shirt can stretch too much on landing before any controller acts. The following command runs only the common 0.60 s prefix and records peak strain and stretch against the original limits. It requires a new CSV path and leaves the existing splits and scores unchanged.

```sh
"$py" -m tasks.laundry.preflight --seeds 102 103 --csv "$root/drop-check.csv"
```

This is a strain diagnostic. It does not certify the other physics checks. The [reference experiment](../../experiments/extraction-controller.md) reports the full-episode scores and the effect of initial strain separately.

## Compare two settling schedules

Use `--baseline` with a second complete run of the same split. The report checks initial cloth, prescribed motion, geometry, software versions and available policy and scorer hashes across runs. Within each run it checks that both policies saw identical physics through the decision. The CSV includes both schedules. Its impact window, drift, speed, gripper acceleration and squeeze measurements are diagnostics only. The original full-trajectory score still applies.

```sh
"$py" -m tasks.laundry.report results/basket-settling --split test \
    --baseline results/basket-control --csv results/basket-settling/paired.csv
"$py" -m tasks.laundry.render results/basket-control/test/depth/nedo-drop-110.npz change.mp4 \
    --compare-settling results/basket-settling/test/depth/nedo-drop-110.npz --speed .5
```

These replays use the same two moving boxes as the contact simulation. Both fingers follow imposed poses and can exceed their target force. Treat the generated actions as experiments with a simplified gripper until a robot model can execute them under load.

### Dual I2RT YAM station

From the repo root, after the CPU environment exists, run the following once
to install MuJoCo and cache the pinned Menagerie model with its license.
The two checks and tests then run offline on CPU.

```sh
sh tasks/laundry/setup-yam.sh
export CUDA_VISIBLE_DEVICES="" WARP_CACHE_PATH=/private/tmp/warp-basket-cache
results/laundry-cpu/bin/python -m tasks.laundry.yam
results/laundry-cpu/bin/python -m tasks.laundry.yam_vbd
results/laundry-cpu/bin/python -m unittest discover -s tests -p 'test_laundry*.py'
```

See [the station checks](../../experiments/yam-station.md) for assumptions.
The older two-box extraction experiments retain their original geometry.

### Dynamic YAM trials and replay

Use the CPU setup above. Run these commands from the repository root. The
two-shirt run can take tens of minutes on CPU. Each output stores evaluator
state at 500 Hz. Keep those files private to the evaluator.

```sh
export CUDA_VISIBLE_DEVICES="" WARP_CACHE_PATH=/private/tmp/warp-basket-cache
python=results/laundry-cpu/bin/python
"$python" -m tasks.laundry.yam_motion
"$python" -m tasks.laundry.yam_cloth results/yam-one32.npz
"$python" -m tasks.laundry.yam_cloth results/yam-two32.npz --count 2
"$python" -m tasks.laundry.yam_drop results/yam-drop100.npz --seed 100 --iterations 8
"$python" -m tasks.laundry.yam_spread results/yam-sweep32.npz --sweep
"$python" -m tasks.laundry.yam_fold results/yam-fold.npz --iterations 8
"$python" -m tasks.laundry.yam_score results/yam-one32.npz
"$python" -m tasks.laundry.yam_score results/yam-two32.npz
"$python" -m tasks.laundry.yam_score results/yam-drop100.npz
"$python" -m tasks.laundry.yam_score results/yam-sweep32.npz --towel
"$python" -m tasks.laundry.yam_render results/yam-two32.npz media/yam-two32.mp4
```

The renderer uses a CPU triangle rasterizer and ffmpeg. For the early eight-iteration
shirt diagnostics, add `--iterations 8` to yam_cloth. Add `--open` for the empty
grasp control. The first 0.55 seconds always use eight iterations. The scorer
accepts `--stride N` for a geometry preview. Use stride 1 for final evidence.

### Controller boundary

[Episode](yam_cloth.py) owns one evolving simulation. It keeps every mesh, joint,
velocity and reaction between calls to `move(duration, target)`. Duration must be
an integral number of 2 ms ticks. Target has two rows, left then right. Each row
contains world X, Y, Z for the downward grasp site in metres, gap from 0 to
0.095 m, then joint 6 angle in radians. Each segment uses a quintic time profile.
IK is checked for every tick before a segment starts. Collisions and actual
motion are physical outcomes. A target may be missed.

A controller receives the result of `observe()`. This includes simulation time,
copied joint positions and velocities, the previous command, and overhead, left
and right ideal camera views in that order. Missing depth is zero. Use
`camera.points(u, v)` for world coordinates. The overhead camera is a design
assumption, 1.45 m above the tabletop. Wrist intrinsics and poses come from
the MJCF. Sensor noise, distortion, latency and real depth range are unmodelled.
[The first policy](yam_policy.py) reads depth and the previous command only.
The runner owns scene construction and the raw recording. The policy receives
no mesh, object IDs, exact forces, solver state or scoring output. This interface
separates responsibilities in Python and does not sandbox arbitrary code.

MuJoCo advances the articulated bodies under gravity with source actuator
bounds. Newton VBD advances the garments against the resulting link transforms.
The summed rigid-side contact force and moment at each body centre of mass
feed the next MuJoCo tick. This explicit exchange has one tick of delay.
Robot-to-robot and robot-to-station collisions are handled in MuJoCo. Newton
handles cloth contacts including all arm capsules, camera boxes, pads and rails.
Self-contact and garment-to-garment contact remain active. See
[measurements and limitations](../../experiments/yam-station.md) before
using any recordings for learning.

Additional CPU fixtures use the same Python environment. The mixed drop runs for
0.8 seconds. The placement trial starts with a pleated towel on the table.
The shorter iteration setting is for debugging only.

```sh
python=results/laundry-cpu/bin/python
"$python" -m tasks.laundry.yam_load results/yam-mixed.npz
"$python" -m tasks.laundry.yam_score results/yam-mixed.npz --mixed
"$python" -m tasks.laundry.yam_place results/yam-place.npz --iterations 8
"$python" -m tasks.laundry.yam_score results/yam-place.npz --towel
"$python" -m tasks.laundry.yam_quarter results/yam-quarter2.npz --iterations 8
"$python" -m tasks.laundry.yam_drop results/yam-shallow100.npz --iterations 8 --shallow
```

Reproduce the first controlled extraction from a loose load and the separate
prepared-shirt spreading experiment with the following commands.

```sh
python=results/laundry-cpu/bin/python
"$python" -m tasks.laundry.yam_drop results/yam-edge101.npz --seed 101 --iterations 8 --edge
"$python" -m tasks.laundry.yam_score results/yam-edge101.npz
"$python" -m tasks.laundry.yam_layout results/yam-layout.npz --iterations 8
"$python" -m tasks.laundry.yam_score results/yam-layout.npz
```

For the loose load, `--edge` aligns the grip using the local depth gradient.
`--squeeze` tightens the command from 5 to 1 mm during transport.
`--raised` also raises the release site by 80 mm. For the layout fixture,
`--second-pass` changes the sleeve sweep and adds a hem sweep.

### Mixed workflow and output bay

The following CPU commands record a three-garment drop, run the first pick,
and audit the complete history including the drop. The saved file carries the
seed, iteration setting, MuJoCo integration state and garment velocities.
Run branches with the same engine versions and model files. The saved state
is private to the simulator. Each controller receives only an observation.

```sh
export CUDA_VISIBLE_DEVICES=""
python=results/laundry-cpu/bin/python
"$python" -m tasks.laundry.yam_workflow results/yam-settled0.npz --settle-only
"$python" -m tasks.laundry.yam_workflow results/yam-workflow0.npz --from-settled results/yam-settled0.npz
"$python" -m tasks.laundry.yam_audit results/yam-workflow0.npz
"$python" -m tasks.laundry.yam_render results/yam-workflow0.npz media/yam-workflow0.mp4
"$python" -m tasks.laundry.yam_square results/yam-deliver.npz --deliver
"$python" -m tasks.laundry.yam_score results/yam-deliver.npz --towel
```

Omit `--from-settled` to run the entire mixed experiment in memory.
Omit `--deliver` to stop the separate prepared towel trial after the half-fold.
The mixed audit checks the whole mesh over each stage's last 200 ms. It also
tracks the two retained garments throughout the first extraction. A garment
can be inside the output region and still be held or unfolded. Location
alone never certifies a folded stack. A geometry stride above one is a
diagnostic preview and cannot pass the full geometry check.

For the successful prepared placement, use `yam_square results/yam-tow19.npz --tow`
and evaluate with `yam_score results/yam-tow19.npz --towel`. The `--deliver`
option reproduces the earlier unsuccessful open-pad slide. The mixed
`yam_workflow` runner accepts `--high` for the higher lift, `--spread` for the
depth-guided sweep or `--stretch` for the opposed grasp. The layout options
run after withdrawal and a fresh overhead observation. They are experiments,
not certified demonstration generators.

### Continue from the mixed basket

```sh
export CUDA_VISIBLE_DEVICES=""
python=results/laundry-cpu/bin/python
"$python" -m tasks.laundry.yam_workflow results/yam-open-panel.npz --pull --then anchor skim_corner
"$python" -m tasks.laundry.yam_audit results/yam-open-panel.npz
"$python" -m tasks.laundry.yam_workflow results/yam-smooth-panel.npz --resume results/yam-open-panel.npz --then smooth
"$python" -m tasks.laundry.yam_panels results/yam-single-shorts.npz shorts --single --height .018
"$python" -m tasks.laundry.yam_panel_audit results/yam-single-shorts.npz
"$python" -m tasks.laundry.yam_square results/yam-tow19.npz --tow
"$python" -m tasks.laundry.yam_stack results/yam-stack0.npz
"$python" -m tasks.laundry.yam_stack results/yam-stack0.npz --audit
```

The first three commands keep all three garments in the scene. Use a new output
file for each branch. The remaining commands isolate the separate problems of
folding a sewn panel and placing an already folded shape on a towel. A stack
support profile samples height at 2 mm intervals across the output bay.
It measures vertical overlap and proximity, without estimating support forces.

To reproduce the most complete mixed-load layout so far, run the following
commands. One file at each stage makes it possible to retry only the next
action while retaining the entire history.

```sh
export CUDA_VISIBLE_DEVICES=""
python=results/laundry-cpu/bin/python
"$python" -m tasks.laundry.yam_workflow results/yam-smooth.npz --pull --then anchor skim_corner smooth --checkpoints results/flat-stages
"$python" -m tasks.laundry.yam_audit results/yam-smooth.npz
"$python" -m tasks.laundry.yam_render results/yam-smooth.npz media/yam-smooth.mp4
"$python" -m tasks.laundry.yam_workflow results/yam-center.npz --resume results/yam-smooth.npz --then center_turn
"$python" -m tasks.laundry.yam_workflow results/yam-center-bay.npz --resume results/yam-center.npz --then fold_ready fold_near fold_ready inside_crease --checkpoints results/yam-center-bay-steps
```

The turn and subsequent fold are experimental. `fold_ready` moves the arms
away from the overhead view for the next depth measurement. Use
`--checkpoints` with a separate directory per attempt. Snapshots contain
all earlier frames and can be large. A resumed run uses the checkpoint's
iteration count and source seed. Check `transfers` for every extraction.
`all_in_bay` only describes location. Check alignment, physical support,
motion after release and full-resolution geometry separately.

### Mixed-load fold, grip checks and second pickup

Continue from the same smooth checkpoint. The controller uses one overhead
image to locate the two near corners separately. The two arms follow slightly
different lines to clear each other's wrists. The commands below are CPU
development trials. They do not export training data.

```sh
export CUDA_VISIBLE_DEVICES=""
python=results/laundry-cpu/bin/python
"$python" -m tasks.laundry.yam_workflow results/yam-inset-fold.npz --resume results/yam-smooth.npz --then center_turn fold_ready inset_corners
"$python" -m tasks.laundry.yam_audit results/yam-inset-fold.npz >results/yam-inset-fold.json
"$python" -m tasks.laundry.yam_render results/yam-inset-fold.npz media/yam-inset-fold.mp4
"$python" -m tasks.laundry.yam_workflow results/yam-inset-bay.npz --resume results/yam-inset-fold.npz --then fold_ready inside_crease
```

The earlier `yam-center-bay` continuation placed the towel inside the bay
with bad layer alignment. Use that known position to test the next pickup
independently of improvements to towel folding.

```sh
"$python" -m tasks.laundry.yam_workflow results/yam-second.npz --resume results/yam-center-bay.npz --then expose_exit clamp_leg --checkpoints results/yam-second-steps
"$python" -m tasks.laundry.yam_audit results/yam-second.npz >results/yam-second.json
```

Each stage in the audit includes its own per-item peak strain and one-based
peak frame. The `pinches` array reports the fraction of each sustained,
constant narrow command (12 mm or less for at least 200 ms) with outward
reaction of at least 1 mN on both fingers of that hand. This helps find a
missed corner. It cannot identify which fabric layer was grasped. Check
panel alignment after release and after transport.

`yam_grasp_probe` runs an isolated towel experiment. `isolate_contact` in the
same module can also examine one already-held item with the recorded arm
state. Both remove other garments, rebuild the solver and invalidate mixed
episode scoring. Do not use them as continuations of an evaluation.

The `inset_corners` example above is a regression case. The camera housings
touch under load. Inspect `rigid_pairs` and `min_camera_gap_mm` in the
audit. To compare wrist spacing, substitute `stagger_corners` or
`wide_corners` and use fresh output paths.

The best verified table fold uses `wide_corners`. Reproduce the run from
the drop and inspect garment-specific strain alongside scene geometry.

```sh
"$python" -m tasks.laundry.yam_workflow results/yam-wide-fold.npz --pull --then anchor skim_corner smooth center_turn fold_ready wide_corners
"$python" -m tasks.laundry.yam_audit results/yam-wide-fold.npz >results/yam-wide-fold.json
"$python" -m tasks.laundry.yam_render results/yam-wide-fold.npz media/yam-wide-fold.mp4
```

`per_item_geometry_ok` requires the full scene checks and the same 15%
strain limit on each item. Look at `item_strain_violations` for affected
stages and frames. Review release, placement and fold quality separately.

### Empty-basket failure replay

The following continues the same `yam-second` recording through the remaining
pickup. These commands reproduce a development failure. The towel ends up
over the edge and the shorts exceed the individual strain limit.

```sh
"$python" -m tasks.laundry.yam_workflow results/yam-third.npz --resume results/yam-second.npz --then ease_panel clear_view fold_leg clear_view deliver_panel expose_exit sleeve_transfer --checkpoints results/third-stages
"$python" -m tasks.laundry.yam_audit results/yam-third.npz >results/yam-third.json
"$python" -m tasks.laundry.yam_render results/yam-third.npz media/yam-third.mp4
"$python" -m tasks.laundry.yam_workflow results/yam-open-third.npz --resume results/yam-third.npz --then clear_view open_collar clear_view
```
