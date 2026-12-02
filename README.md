# fold-by-code

Can a terminal coding agent write, debug, and evolve a reusable Python control library that folds deformable garments in simulation—without training a neural policy?

`fold-by-code` pairs a coding agent ([rho-agent](https://github.com/smith-nathanh/rho-agent)) with the [LeHome Challenge](https://github.com/lehome-official/lehome-challenge) simulator (NVIDIA Isaac Sim 5.1, two 6-DOF SO-101 arms, an overhead RGB+depth camera, and two wrist RGB cameras). Rather than outputting raw actions token-by-token or training a VLA on demonstrations, the agent interacts with the simulator through a lightweight Python client (`foldkit`), inspects camera frames, writes geometry- and depth-driven folding code into a persistent Git-backed `work/` library, and hands that library forward across sessions for zero-shot evaluation. See [experiments/](experiments/README.md) for experiment logs and results.

<p align="center">
  <img src="media/autonomous-fold-179steps.gif" alt="Autonomous 179-step shorts fold by evolved work.fold library" width="480" />
</p>

| Start (step 0) | Mid-carry (step 110) | Folded (step 175) |
|---|---|---|
| ![Start](media/fold-start.png) | ![Mid-carry](media/fold-mid.png) | ![Folded](media/fold-end.png) |

## Repository layout

```text
fold-by-code/
├── README.md        # overview, quick start, related work
├── TASK.md          # the agent's task brief and foldkit API reference
├── foldkit/         # Python control client, HTTP bridge, kinematics, scene, eval suite, autoresearch
├── experiments/     # experiment logs and index (see experiments/README.md)
├── splits/          # frozen disjoint Train (20), Dev (8 / 32 trials), Test (20 / 200 trials) manifests
├── starts/          # fixed pose sets used in early shorts runs
├── scripts/         # SkyPilot submission, simulator observer, practice runner, autoresearch driver
├── sky/             # SkyPilot GCP L4 job specs
├── tests/           # CPU unit tests (34 tests, no Isaac required)
├── notes/           # engineering notes
└── media/           # stills and GIF of an autonomous 179-step fold
```

## Quick start

### 1. Run the CPU test suite locally (no GPU / Isaac required)

```bash
uv run --locked python -m unittest discover -s tests -v
```

This exercises the HTTP bridge, in-place multi-garment practice pool & category switching, analytical SO-101 IK & `cartesian_path` interpolation, `eval_suite` sanitization, autoresearch keep/discard logic, and split disjointness across all 48 garments.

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
```

The simulator uses the pinned LeHome fork revision `5ea947ed83abf414180f4c503dbb31b9d6aa39f8` inside [IliaLarchenko/lehome_solution](https://github.com/IliaLarchenko/lehome_solution) (`ca73828d82b61ad6cf60a0069f67892359a902d7`).

## Related work

- **LeHome Challenge & BC+RL baseline:** [LeHome Challenge](https://github.com/lehome-official/lehome-challenge) and Ilia Larchenko's winning specialist policy ([write-up](https://ilialarchenko.com/projects/lehome2026/#results), [code](https://github.com/IliaLarchenko/lehome_solution), [checkpoint](https://huggingface.co/IliaLarchenko/lehome_sim): 79.63% overall — 93.5% shorts, 80.5% long pants, 74.5% long-sleeved tops, 70.0% short-sleeved tops).
- **Coding agents as robot controllers:** [Embodied First Exam (EFE)](https://github.com/mll-lab-nu/embodied-first-exam) and [Robocurve's Codex vs. Inspect Robots comparison](https://robocurve.org/blog/codex-vs-inspect-robots/), which motivated giving a terminal coding agent a clean Python robot client rather than single-action tool calls.
- **Iterative code-as-policy & agentic skill synthesis:** Related research exploring LLMs writing, debugging, and evolving executable robot control code across trials includes ASPIRE, SEAR, HexaShell, and Apple's AMP.
