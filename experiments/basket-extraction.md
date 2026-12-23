# Can a gripper extract one of two shirts?

**Yes, in a small CPU simulation.** With two shirts dropped into a basket, NeDO made one clean extraction in five starts. Newton VBD put a shirt on the table once, but lost the pinch during transport. Neither solver consistently handled the dropped loads. This is a test of a fixed motion and cloth contact, with no learned controller or human demonstrations.

Watch the dropped shirts (local `media/basket-drop.mp4`) · Watch the prepared grasp (local `media/basket-ridge.mp4`) · [All 24 trial scores](basket-extraction.csv)

## What happened

The clips show the same start and jaw trajectory for both solvers at half speed. The orange shirt starts above the blue one. Basket walls are drawn behind the cloth so that the grasp is visible. They remain solid in the simulation.

| Start | Solver | Orange on table | Controlled transfer | Clean transfer |
|---|---|---:|---:|---:|
| Two bent shirts dropped from above the rim | NeDO | 2/5 | 1/5 | **1/5** |
| Same drops | Newton VBD | 1/5 | 0/5 | **0/5** |
| Raised fold presented to the jaws | NeDO | 5/5 | 4/5 | **3/5** |
| Same prepared starts | Newton VBD | 0/5 | 0/5 | **0/5** |
| Flat upper shirt | Each solver | 0/1 | 0/1 | 0/1 |
| Raised fold with jaws held open | Each solver | 0/1 | 0/1 | 0/1 |

The lower shirt stayed inside in every trial. Both solvers ran on the local Mac CPU. Median time per 3.9 s trial, including setup and recording but excluding scoring and rendering, was about 40 s for NeDO and 102 s for VBD. Trials ran concurrently and used a warmed Warp cache. Use these times for rough local planning only. GPU time was zero.

**Why watch drop 1.** Both solvers put orange on the table. NeDO held the entire shirt at least 12.9 cm above the rim during the raised pause, maintained opposing jaw forces until opening, and displaced the blue shirt's vertex centroid by at most 1.1 cm horizontally relative to its settled position. VBD first lost opposing force at 2.187 s, well before the 2.980 s opening command. Its peak 99th-percentile edge strain was 38.6%. An endpoint-only score would have rewarded both.

**Borderline cases.** In NeDO drop 2, the orange shirt reached the table and remained between the fingers during descent, but the opposing force check failed for two steps (6.7 ms). We counted it as a failure. Prepared start 1 also lost opposing force. Prepared start 3 exceeded the 15% strain screen at 15.49%. The other three prepared starts passed. The blue shirt moved 4.2–5.8 cm in those three successes. A future policy needs a fresh observation of the pile after each extraction.

## What this tests

- [Scene and motion](../tasks/laundry/scene.py). Two independent, procedurally sewn T-shirts each have 346 vertices and 644 triangles, with an open neck, hem and cuffs. They measure 32 × 24 cm when flat. The basket interior measures 42 × 38 × 15 cm. An adjacent 60 × 64 cm work surface sits 8 cm above the basket floor.
- In `drop`, both shirts start in the air with their lowest points at 16 and 28 cm. Each has independent bends, yaw and translation. Before release, the generator relaxes the seams toward their sewn edge lengths. In `ridge`, the upper shirt has a central raised fold. Seed 0 is centered, and seeds 1–4 apply independent offsets up to 12 mm per axis and yaw up to 0.10 radian per garment. The controls use seed 0.
- [CPU runner](../tasks/laundry/experiment.py). Both garments collide in one Newton model with gravity, self-contact and contact between garments. Two position-driven box fingers descend, close to 28 mm with tips 36 mm above the basket floor, lift, pause, move 54 cm, lower, open and retract. No cloth vertex is pinned, attached to a finger, moved by the controller or reset during the episode. Jaw motion is prescribed regardless of load. There are no articulated arms, cameras, force limits or feedback policy.
- [Newton 1.8.0](https://github.com/newton-physics/newton/tree/v1.8.0) and the [pinned newton-neural NeDO implementation](https://github.com/newton-physics/newton-neural/tree/64911417bcb9b3fcd5105087c52ba47da4ac3733) share the same initial vertex coordinates, mesh, material inputs, static boxes, motion, full-surface rigid contacts, 300 Hz and four iterations per step. NeDO uses FP32 without compilation. VBD uses its CPU path with tile solves off. Native contact penalties, initialization and update rules differ. Equal iteration counts do not imply equal convergence.
- The initial motion was tuned on prepared examples, including NeDO aperture and height sweeps. The comparison asks whether this particular motion works under each solver. A different controller, resolution or solver budget might change the ordering. The seeds are development examples. No inference about real clothing or general success rates follows from five starts.

## How a trial earns credit

[Scoring](../tasks/laundry/score.py) uses all 1,171 states, including the initial frame. Rendering is independent.

1. **On table** requires every orange vertex over the work surface throughout the last 200 ms, with its lowest point within 12 mm above the surface and at most 1 mm below it.
2. **Controlled transfer** also requires both shirts inside at 0.40 s, the lower shirt inside thereafter, all of orange above the rim throughout 1.60–1.82 s, at least 1 mN of opposing horizontal force on each jaw from 1.60 through 2.98 s, and the jaws clear and unloaded after withdrawal. Force is the summed rigid-side contact force by shirt and finger. The recorder logs it for diagnosis. These are simulated reactions, with no hardware calibration.
3. **Clean transfer** also requires no detected self or inter-shirt crossings, less than 3 mm intrusion into any finger or station box, no saturated monitored cloth buffers, peak edge length at most 2.5 times rest, and at most 15% absolute edge strain at the 99th percentile of unique edges in every frame. These are engineering screens. [The intersection checks](../tasks/laundry/intersections.py) can miss coplanar overlap, contacts between steps and inadequate layer thickness.

We checked that all 12 pairs had identical initial positions, rest meshes, connectivity, station geometry, timestamps and jaw paths. The two solvers then settled the garments independently. On this machine, a repeat of drop 1 on both solvers and prepared start 0 on NeDO reproduced every recorded position and jaw force exactly. No strict surface crossings or box intrusions were detected in the 24 scored runs.

**Why some earlier trials were discarded.** Vertex-only contact allowed a cloth triangle to enter a finger by 6.6 mm. The scored setup enables edge and face contacts too. Narrower grasps overflowed the default self-contact buffers, so both solvers use 96 vertex and 128 edge slots. A preliminary drop generator stretched seams before gravity acted. The three preliminary drops included two apparent NeDO transfers, both with excessive strain. We reduced the initial bends, added a relaxation pass, checked all five starting meshes and reran both solvers. The table includes every trial of the revised fixtures.

## Reproduce locally

From the repository root, install once with `uv`, `curl` and `tar`. The separate environment preserves the LeHome dependencies. The setup script checks the source archive hash. The runner explicitly selects CPU and does not invoke a cloud launcher.

```sh
sh tasks/laundry/setup-cpu.sh
py=results/laundry-cpu/bin/python
"$py" -m tasks.laundry.experiment --case drop --seeds 0 1 2 3 4
"$py" -m tasks.laundry.experiment --case ridge --seeds 0 1 2 3 4
"$py" -m tasks.laundry.experiment --case open
"$py" -m tasks.laundry.experiment --case flat
"$py" -m unittest discover -s tests -p 'test_laundry*.py'
```

Each command defaults to both solvers. Use `--solver nedo` or `--solver vbd` for one. Each run writes one JSON score and a compressed NPZ with the complete trajectory, force and geometry data. Use a different `--out` directory for a new configuration to preserve previous captures. To replay a pair with FFmpeg installed, run

```sh
"$py" -m tasks.laundry.render results/basket/nedo-drop-1.npz drop.mp4 \
    --compare results/basket/vbd-drop-1.npz --speed 0.5
```

## Where this fits in a full load

Keep NeDO as a candidate for the next CPU experiments. The simulator can generate positive examples, misses and slips. The largest open question is whether an agent can find usable grasps on newly settled loads and recover from failed ones. A fixed center pinch missed three of five drops with NeDO.

The runner separates the continuous simulation from the two-item scorer. It accepts additional garments and longer jaw trajectories, and a short test keeps a third garment on the work surface. For the [basket-to-stack workflow](../notes/basket-to-stack.md), keep the same evolving world through each action. Add grippers with force limits, a second arm, camera observations, full-size garment variants and independent layout, fold and stack checks. The current test stops with a crumpled garment on the work surface. It does not demonstrate those later stages.
