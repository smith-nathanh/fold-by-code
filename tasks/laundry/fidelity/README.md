# CPU cloth validation

Use these tests to decide whether the simulator is suitable for generating demonstrations. Keep the policy, extraction benchmark and physics review independent. [Measurements and decision](../../../experiments/yam-fidelity/README.md)

## Run locally

Start at the fold-by-code root with the [pinned CPU setup](../README.md) and the YAM assets for station runs. The standalone probes need no robot assets. These commands use the local CPU only.

```sh
export CUDA_VISIBLE_DEVICES=""
py=results/laundry-cpu/bin/python
pkg=tasks.laundry.fidelity
"$py" -m unittest discover -s tests -p 'test_laundry*.py'
"$py" -m "$pkg.suite" results/probe --backend nedo-area --iterations 32 --contact-only
"$py" -m "$pkg.report" results/probe-report results/probe
WORKERS=2 sh tasks/laundry/fidelity/sweep.sh results/full-study
```

The last command runs the full sweep, which can take hours. Each directory contains a frozen schedule and a numbered JSON result per measurement. Resume an interrupted run with the same command. **Use a new directory after code or dependency changes.** The runner checks schedule identity only. Read `report/fixtures.csv` for individual measurements and `report/configurations.csv` for groups with standard plate and fixed-gap probes. Read `report/sensitivity.csv` for matched probes when halving mesh spacing, doubling frequency or doubling iterations. Two failures can agree. Use `both_pass` to distinguish paired passes. A blank axial result means unmeasured. A recorded simulation error invalidates a group. The cost column gives wall seconds per simulated second including instrumentation, excluding environment setup. Compare like schedules on an idle machine for budgeting.

### Reference station replay

Use the archived v1 practice capture or regenerate practice ID 0 with the [benchmark runner](../extraction/README.md). Use a fresh replay destination for each condition. The example replays one condition.

```sh
ref=results/yam-extraction-v1-practice-000/trajectory.npz
out=results/study
"$py" -m "$pkg.station" "$ref" "$out/nedo32" nedo 32
"$py" -m "$pkg.review" "$ref" "$out/review"
"$py" -m "$pkg.review" "$ref" "$out/review" "$out/nedo32"
```

Repeat with `vbd 8`, `vbd 32`, `nedo 8`, `nedo-anchored 32` and `nedo-area 32`. Review accepts multiple replay folders after the output argument. With no replay folder it reviews the original. An independently generated file can have a different hash even with identical motion.

Every condition starts from the same two suspended shirts, with uniform solver effort from the first drop tick. MuJoCo controls the arms and receives Newton's contact wrenches on the next tick. This bypasses the NeDO finger linkage issue. Compare the *submitted commands* with the original at all 5,400 ticks. Joint positions, grasp location and settled cloth may change. We hold the policy output fixed, so this tests physical sensitivity without replanning. Never restore a NeDO episode from a VBD checkpoint. The recording lacks NeDO optimizer history and tangential contact state.

The station review is specific to the left-hand pickup of shirt 1 in practice 000. It recomputes full-rate geometry and checks the last 200 ms of the programmed pause before the carry. Require a stationary target, continuous hand load, no other moving-body contacts above 1 mN, no rigid contacts and conservative clearance of the shirt from the floor, walls and other shirt. A missing measurement fails review. The vertical residual is the absolute difference between the mean reported support and weight plus change of vertical momentum per second, divided by weight. Require under 5%. The `audit_success` field covers this hold and v1 task checks only. The independent training-data review also requires contact, convergence and replay evidence.

## What each test means

- **Sticking and sliding** use a 120 mm square on a level plate. After 100 ms settling, apply lateral acceleration equal to 0.5, 0.9, 1.1 or 1.5 times μg for 300 ms. μ = √(0.45 × 0.8) = 0.6. Below the limit, require absolute mean displacement rate under 0.1 mm/s. This includes elastic startup. The separate ramp check allows 100 ms to load and 100 ms to settle first. Above the limit, require final mass-weighted speed within 10% of (ratio − 1)μg × 0.3 s. Check mean normal load within 5% of weight.
- **Pinch and release** use 80 × 120 mm hanging strips, one, two or four layers and kinematic boxes matching the YAM pad size. Close without gravity to (layers + 1) × collision radius minus 0.3 mm. Apply gravity for 300 ms. Require every top edge above −10 mm, under 2 mm top-edge drift per layer over the final 200 ms, positive squeeze and under 5% vertical force residual. Open to 60 mm in 50 ms. After 150 ms require all material below −70 mm and less than 1 mN per force component over the last 50 ms. A dropped stack cannot pass release. A fixed-gap loss may reflect insufficient squeeze.
- **Force regulation** uses the same stacks. After initial closure, a bounded controller targets 0.08 N per pad, preloading for 200 ms and adjusting throughout suspension. Require RMS relative normal force error below 10% as well as the hold and release checks. This deliberately small test load isolates mesh sensitivity. It is independent of the YAM actuator model.
- **Squeeze sensitivity** repeats the single-layer test at 0.08, 1 and 5 N per pad. The servo uses a slower proportionality between load error and speed above 0.2 N, with a higher absolute speed limit. A separate 10 mm test repeats the 5 N condition for the area variant. The station review projects the pad and finger reactions onto each jaw axis, then averages the weaker jaw's outward force over the hold. Compare that value with the fixture load. Half the sum of force magnitudes includes shear.
- **Pull-out** doubles the applied body load every 50 ms up to 128× weight. Record the first applied load at which any top edge falls below −15 mm. This is a coarse dynamic escape measurement. Blank means no initial hold or no escape in range. Inspect `hold` to distinguish these. Single layers also get separate 0.1 and 0.6 mm closure probes.
- **Stretch and bend** clamp 20 mm of a 120 mm strip and observe the free tip over the last 100 ms of a 400 ms run. Vary stretch or bending stiffness by 4×. The stretch screen compares extension under 5g to the uniform strip estimate ρaL²/(2E) with 2D Young's modulus E = 4μ(μ + λ)/(2μ + λ), allowing 15%. Cantilever droop is transient. Its raw pass flag checks only a broad physical range. For a quantitative bending check use the two-triangle hinge. Compare 200 ms of angle samples to a linearized damped spring solved with backward Euler at the same timestep, requiring relative L2 error under 5%.

These thresholds are engineering screens. Real fabric calibration still needs measured masses, thickness under load, droop, pull-out curves, friction and repeated real releases. The 5 mm numerical contact radius does not establish real garment thickness.

## Solvers

[backend.py](backend.py) shares the station material and rigid contact setup. VBD remains the v1 baseline. NeDO runs with external rigid bodies, using the pinned CPU build from [setup-cpu.sh](../setup-cpu.sh). The optional quadratic penalty, [anchored friction and area variants](anchored.py) are experimental. The latter two store tangential displacement in body coordinates per shape and cloth simplex, clamp shear at the Coulomb limit and discard unloaded history. Cloth self-contact stays with NeDO. Changes in the detected simplex can reset a sticking point.

The area variant distributes each vertex's rest area over detected contacts per rigid shape. It scales the normal penalty using an assumed 20 kPa over 1 mm. [FabricBench, Appendix B.3](https://arxiv.org/html/2611.31577v1) motivated testing contact area. This prototype retains NeDO's cubic law and approximates pad coverage from discrete contacts. Small pad footprints can be poorly sampled. The implementation uses private Newton interfaces and depends on the pinned versions.

## Pad footprint and compression study

All measurements here are simulated. The actual YAM pad collision box measures 14.4 × 16.4 mm on its broad face. With the centre 4 mm below the strip's top edge, the initial flat overlap is 175.68 mm². [footprint.py](footprint.py) clips each candidate triangle in local pad coordinates, computes its projected area and barycentric centroid, and evaluates the pressure there. Vertex and edge records would count the same patch again, so they contribute zero on these faces. Newton continues to detect contact. Only records within 45° of a broad face normal receive the projected treatment. Narrow sides still use the previous area law.

The pressure assumption is 20 kPa × (indentation / 1 mm)². The pressure scale, reference compression, collision search radius and onset of pad contact are separate quantities. This integrates pressure over the projected footprint using one point per clipped triangle. It is approximate on curved or tilted material. Multiple overlying triangles may contribute on crumpled cloth. The detector's candidate set and contact filtering can also change the load. The pad model recognizes the pinned YAM box dimensions. Revisit detection when changing hardware.

| CPU variant | Pad contact onset per side | Treatment |
|---|---:|---|
| `nedo-area` | 5 mm | Original rest-area weighting |
| `nedo-pad` | 5 mm | Projected pressure on broad faces |
| `nedo-thin` | 1.5 mm on broad faces only | Failed comparison, side contacts remain at 5 mm |
| `nedo-shell` | 1.5 mm on all pad surfaces | Same broad-face pressure with consistent edge clearance and corrected torque arm |

The 1.5 mm onset is a sensitivity test. It is not a measurement of textile thickness. Cloth self-contact retains the 5 mm interaction distance, so the uncompressed stack spacing is twice the pad onset plus 5 mm per additional layer. The rest of the finger geometry still uses standard area contacts.

### Reproduce the probes and replays

Use the environment variables from the reference station section. These are long CPU runs. Use new output paths for new code. Run all three sets of probes before collecting results.

```sh
root=results/pad-study
"$py" -m "$pkg.pads" "$root/probes" --workers 2
"$py" -m "$pkg.pads" "$root/probes" --shell --workers 2
"$py" -m "$pkg.pads" "$root/probes" --doubled --workers 2
"$py" -m "$pkg.pads" "$root/probes" --report "$root/report"
"$py" -m "$pkg.curves" "$root/report/curves.csv" "$root/report/curves.svg"
for backend in nedo-area nedo-pad nedo-thin nedo-shell; do
    "$py" -m "$pkg.station" "$ref" "$root/$backend" "$backend" 32 --physics-hz 2000
    "$py" -m "$pkg.review" "$ref" "$root/report/station" "$root/$backend"
done
```

The fixture runs on 10 and 20 mm meshes at 2,000 Hz with 32 iterations. It records three independent tests for each layer count.

- Close and reopen the pads without gravity. Move for 20 ms and pause for 20 ms per step. Record the mean and standard deviation of normal force per pad over the final 10 ms. Require a rising loading curve and less than 1 mN at the final open position. Check agreement across meshes separately.
- Target 5 N per pad, suspend the strips, then release. Use the force and slip criteria above. Repeat the single-layer projected-face case at 64 iterations. On doubled strips, compare 1 N and 5 N at 32, 64 and 128 iterations.
- Target 0.08 N per pad. After the hold, freeze the measured gap for the stepped pull test. Require load control and support balance before interpreting the escape step. The escape load is quantized by factors of two and includes inertia.

For high-rate replays, MuJoCo and Newton both advance at 0.5 ms. Each original 2 ms segment gets three intermediate linear targets followed by the exact recorded endpoint. The initial target is stationary. The reviewer verifies all targets and timestamps. It compares state at the original 500 Hz endpoints and checks geometry, grip, support and release at every physics tick. The 500 Hz policy runner and training-data contract stay unchanged. Higher-rate trajectories are audit artifacts only.

## Cloth against cloth

Run `WORKERS=2 sh tasks/laundry/fidelity/intercloth.sh results/sheets` from the repository root on CPU. The optional second argument is the original 500 Hz practice 000 trajectory. Use a fresh output folder. The script runs controller-free tests, writes the measurements, checks admission, then runs the recorded plan and the new depth-based plan in sequence. Expect a long CPU run. Raw trajectories stay in the results directory. A failed or incomplete gate blocks the station command. The v1 benchmark and training export rules remain unchanged.

### Tests and decision rule

The sheet fixture has a 60 mm square upper panel and a supported 160 × 120 mm lower panel. No rigid shapes or grippers are present. Separate sheets have independent vertices.

- For compression, build the contact candidate lists at the initial 5 mm spacing and evaluate the actual internal contact forces at prescribed gaps. Test aligned grids and a 3 mm lateral shift at five closures from 0 to 1 mm. Require summed normal load within 5% of the pressure model (10 µN absolute floor) and net internal force below 0.1 mN. The reference value is an engineering assumption of 20 kPa × (closure / 1 mm)² over the patch. A match checks the integration of this law. It cannot validate the material against real fabric.
- For sliding, settle for 50 ms and apply lateral acceleration for 100 ms with μ = 0.8. Require drift under 0.1 mm/s at 0.5× and 0.9× the limit. Require final speed within 10% of 78.48 or 392.4 mm/s at 1.1× or 1.5×. The sheet must remain over the support.
- Repeat both tests at 10 and 20 mm spacing, with 32, 64 and 128 iterations at 2,000 Hz. The resulting 36 checks plus 12 grip checks are required by [layer_gate.py](layer_gate.py). Both meshes must hold and release two layers at 1 N and 5 N, and four layers at 5 N, at **both** 64 and 128 iterations. The force, squeeze, drift and release tests are the same as in the pad study. Four additional trials with four layers at 1 N run as supplementary checks outside the original 48.

The last step runs [pair.py](pair.py). It verifies the source and capture hashes, matches all 1,200 settling ticks of cloth, joints and commands, then reconstructs the overhead camera at 0.6 s from the recorded replay. It regenerates the depth plan and checks both full command streams against their respective sources. The motion report times the first lower-shirt vertex rising 10 mm from its own height at the start of lifting (3.7 s) and any vertex reaching the 120 mm rim. The task score independently checks containment continuously from 0.6 s.

### Model limits

The optional `nedo-layers` backend keeps projected pad contact. It uses connected mesh components as panel identities and finds the nearest candidate triangle on each other component at each material vertex. Smaller panels supply rest-area weights. Equal-area panels contribute half from each side. Each contact distributes equal and opposite forces to the vertex and the triangle. Elastic tangential displacement persists per vertex and opposing panel, with a Coulomb cap and reset on separation. The final force export commits the history, so callers must request CONTACT_F every tick as the rig and station do. Restart from the initial drop.

The model retains the NeDO vertex and edge laws inside each connected component. This experiment addresses **different garments**, not two folds of one continuous shirt. It uses vertex-to-triangle samples between components, without a separate cross-component edge force. A single nearest patch per opposing component can miss multiple folds or a thin edge crossing. Switching the nearest triangle can carry shear to another patch. Keep independent full-rate crossing and strain checks enabled. The grip tests start with aligned flat strips. They do not cover arbitrary piles.

### Style3D control

[style_probe.py](style_probe.py) uses Newton 1.8's built-in Style3D with 10 nonlinear iterations (default) and 20 for the doubled grip run, with its default linear solver. These iteration counts have different meanings from NeDO's. We match panel geometry, density, nominal contact spacing, jaw motion protocol, rigid friction and timestep. Material formulations differ. The build accepts particle-only rigid contact and lacks a contact-force observable. The adapter evaluates the same Newton body-particle force function at the accepted positions to recover jaw reactions without feeding them back into the solve. For the sheet test, inactive vertices give zero contact stiffness in this build. The lower sheet participates dynamically within each tick and is restored to its rest pose with zero velocity at each boundary. This is an approximate support. Results apply only to this configuration. The comparison does not evaluate an external modified Style3D implementation.
