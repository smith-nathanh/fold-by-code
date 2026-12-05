# fold-by-code

Can a terminal coding agent write and evolve a reusable Python control library that folds deformable garments in simulation—without training a neural policy?

`fold-by-code` connects a coding agent ([rho-agent](https://github.com/smith-nathanh/rho-agent)) to the [LeHome Challenge](https://github.com/lehome-official/lehome-challenge) simulator (NVIDIA Isaac Sim 5.1, two 6-DOF SO-101 arms, an overhead RGB+depth camera, and two wrist RGB cameras). Instead of predicting low-level actions directly from a neural network, the agent inspects camera frames, writes geometry- and depth-driven Python code in a persistent `work/` library, and refines it across practice sessions until the resulting code can fold garments autonomously with no LLM in the loop.

For full experiment write-ups and results, see [experiments/](experiments/README.md).

| Long-sleeve top (held-out Dev, zero-shot, 329 steps) | Long trousers (479 steps) |
|---|---|
| ![Autonomous 329-step long-sleeve top fold](media/top-long-fold-329steps.gif) | ![Autonomous 479-step long trousers fold](media/pant-long-fold-479steps.gif) |

## How the agent controls the robot

The simulator pauses whenever the agent holds an observation—thinking, viewing images, and writing code cost zero simulation steps. From the terminal, the agent imports `foldkit.Robot` (talking over localhost HTTP to the evaluator's bridge) and runs a standard observe → plan → submit loop:

1. **Observe (`r.observe()`):** Reads the three camera frames (overhead RGB + 480×640 depth, left/right wrist RGB), 12 measured joint angles (6 per arm: shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll, gripper), joint torques, modelled gripper poses, and remaining step/episode budgets.
2. **Perceive & plan in Python:** Uses `foldkit` helpers to project overhead pixels/depth into 3D world coordinates (`r.locate`, `r.cloud`, `r.table_height`), convert to arm base frames (`r.to_base`), solve analytical 5-DOF SO-101 inverse kinematics (`r.ik_to`, `r.fk`), and generate smooth multi-step trajectories (`r.cartesian_path`, `r.joint_path`).
3. **Submit action chunks (`r.submit(frame, rows)`):** Sends a list of up to 300 successive 12-angle absolute joint targets (in radians, left arm then right). The bridge steps Isaac Sim one target at a time, stops early as soon as LeHome's landmark fold checker detects `success` (or if physics diverges), and returns the resulting observation.
4. **Build a reusable library (`work/`):** Rather than hardcoding joint trajectories for one start, the agent builds general perception, classification, grasping, and folding modules under `work/` with a standalone entrypoint (`python -m work.fold`), plus lightweight observation fixtures and offline regression tests. After practice, `python -m work.fold` is evaluated zero-shot (**$0 LLM**) on held-out garments and poses.

## What the agent sees (isolated workspace)

When a practice or evaluation run executes on the VM, the agent runs as an unprivileged user (`laundryactor`) inside a freshly staged workspace and **never** sees this repository, past experiments, data splits, simulator logs, or evaluator code (`bridge.py`, `eval_suite.py`).

```text
/var/tmp/laundry-practice-XXXXXXXX/workspace/
├── TASK.md              # task brief, fold rules, and foldkit API reference
├── DEV_REPORT.md        # (autoresearch rounds only) anonymized per-category Dev pass rates
├── pyproject.toml       # Python environment metadata
├── uv.lock
├── .python-version
├── foldkit/             # public client only (no bridge, eval_suite, or autoresearch)
│   ├── __init__.py
│   ├── client.py        # Robot HTTP client (observe, submit, reset, locate, table_height)
│   ├── kinematics.py    # analytical SO-101 FK/IK, joint_path, cartesian_path
│   ├── scene.py         # overhead depth decoding & world/camera transforms
│   ├── png.py           # RGB/PNG encoding & decoding
│   └── so101_chain.json # SO-101 URDF kinematic chain
├── scratch/             # ephemeral debug PNGs and throwaway probes (not carried over)
└── work/                # persistent Git repo carried between rounds (empty on Round 1)
    ├── __init__.py
    ├── fold.py          # autonomous entrypoint evaluated blind via `python -m work.fold`
    ├── README.md        # agent's notes on verified behavior and dead ends
    ├── fixtures/        # compact saved observations for fast offline testing
    └── tests/           # agent's offline perception & planning regression tests
```

Evaluator files (`experiments/`, `splits/`, `scripts/`, logs) remain inside `chmod 700 "$HOME"`, `iptables` blocks `laundryactor` from all local ports except the bridge (`8765`) and cloud metadata (`169.254.169.254`), and a preflight script verifies isolation before the agent's first turn.

## Repository layout

```text
fold-by-code/
├── README.md        # overview, agent interface, quick start, related work
├── TASK.md          # the agent's task brief and foldkit API reference
├── foldkit/         # Python control client, HTTP bridge, kinematics, scene, eval suite, autoresearch
├── experiments/     # experiment logs and index (see experiments/README.md)
├── splits/          # frozen disjoint Train (20), Dev (8 / 32 trials), Test (20 / 200 trials) manifests
├── starts/          # fixed pose sets used in early shorts runs
├── scripts/         # SkyPilot submission, simulator observer, practice runner, autoresearch driver
├── sky/             # SkyPilot GCP L4 job specs
├── tests/           # CPU unit tests (34 tests, no Isaac required)
├── notes/           # engineering notes
└── media/           # GIFs of autonomous multi-step folds by evolved work.fold
```

## Quick start

### 1. Run the CPU test suite locally (no GPU / Isaac required)

```bash
uv run --locked python -m unittest discover -s tests -v
```

This exercises the HTTP bridge, in-place multi-garment practice pool & category switching, analytical SO-101 IK & `cartesian_path` interpolation, `eval_suite` sanitization, autoresearch score-history reporting, and split disjointness across all 48 garments.

### 2. Run a cloud practice session or zero-shot evaluation (SkyPilot + GCP L4)

`scripts/submit-practice.py` stages committed code (`git archive HEAD`), installs [rho-agent](https://github.com/smith-nathanh/rho-agent) on the VM from its pinned GitHub commit (`4640915`), and syncs results back locally into `results/` (gitignored).

Supply your API key (`ANTHROPIC_API_KEY` for `claude-*` or `OPENAI_API_KEY` for `gpt-*`) via environment variable, a local `.env`, or `--env-file`:

```bash
# Multi-garment clean-slate practice session (agent switches freely across splits/train.json)
python scripts/submit-practice.py \
  --train-split splits/train.json \
  --episodes 32 --budget 600 \
  --model claude-fable-5-2 --reasoning-effort medium \
  --max-cost 15 --env-file /path/to/.env

# Zero-shot evaluation of a frozen work/ library on the 32-trial Dev suite ($0 LLM)
python scripts/submit-practice.py \
  --prior-work results/<run>/work \
  --eval-suite splits/dev.json \
  --eval-module work.fold \
  --budget 600

# Multi-round clean-slate autoresearch loop (up to 4 rounds, $40 total cap)
python scripts/autoresearch.py \
  --run-dir results/e007-fable \
  --train-split splits/train.json \
  --dev-split splits/dev.json \
  --model claude-fable-5-2 \
  --max-rounds 4 --max-total-cost 40 \
  --env-file /path/to/.env

# Go back to an existing library and have the agent work on long trousers only
python scripts/autoresearch.py \
  --run-dir results/<new-run> \
  --initial-work <work folder of the round to start from> \
  --initial-summary results/<run>/round-NN-summary.json \
  --only pant_long --demos results/demos/practice-demos.json \
  --train-split splits/train.json --dev-split splits/dev.json \
  --max-rounds 2
```

The loop prints where each round's `work/` is and which round scored best; `<run>/current` is always the latest round's, not the best. Every session continues from the one before it and is told each earlier round's Dev score. Nothing is promoted or discarded automatically.

The simulator uses the pinned LeHome fork revision `5ea947ed83abf414180f4c503dbb31b9d6aa39f8` inside [IliaLarchenko/lehome_solution](https://github.com/IliaLarchenko/lehome_solution) (`ca73828d82b61ad6cf60a0069f67892359a902d7`).

## Related work

- **LeHome Challenge & BC+RL baseline:** [LeHome Challenge](https://github.com/lehome-official/lehome-challenge) and Ilia Larchenko's winning specialist policy ([write-up](https://ilialarchenko.com/projects/lehome2026/#results), [code](https://github.com/IliaLarchenko/lehome_solution), [checkpoint](https://huggingface.co/IliaLarchenko/lehome_sim): 79.63% overall — 93.5% shorts, 80.5% long pants, 74.5% long-sleeved tops, 70.0% short-sleeved tops).
- **Robot-use & coding agents as robot controllers:** [OpenRUA](https://github.com/terminalworld/OpenRUA) (*Robot-Use Agents Are Zero-Shot Visuomotor Policies*), [Embodied First Exam (EFE)](https://github.com/mll-lab-nu/embodied-first-exam), and [Robocurve's Codex vs. Inspect Robots comparison](https://robocurve.org/blog/codex-vs-inspect-robots/), which explore giving terminal coding agents direct camera/depth file access and Python robot control rather than single-action tool calls.
- **Iterative code-as-policy & agentic skill synthesis:** Related research exploring LLMs writing, debugging, and evolving executable robot control code across trials includes ASPIRE, SEAR, HexaShell, and Apple's AMP.
