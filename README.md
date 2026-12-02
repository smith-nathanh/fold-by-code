# fold-by-code

Can a terminal coding agent write, debug, and evolve a reusable Python control library that folds deformable garments in simulation—without training a neural policy?

`fold-by-code` pairs a coding agent ([rho-agent](https://github.com/smith-nathanh/rho-agent)) with the [LeHome Challenge](https://github.com/lehome-official/lehome-challenge) simulator (NVIDIA Isaac Sim 5.1, two 6-DOF SO-101 arms, an overhead RGB+depth camera, and two wrist RGB cameras). Rather than outputting raw actions token-by-token or training a VLA on demonstrations, the agent interacts with the simulator through a lightweight Python client (`foldkit`), inspects camera frames, writes geometry- and depth-driven folding code into a persistent Git-backed `work/` library, and hands that library forward across sessions for zero-shot evaluation.

<p align="center">
  <img src="media/autonomous-fold-179steps.gif" alt="Autonomous 179-step shorts fold by evolved work.fold library" width="480" />
</p>

| Start (step 0) | Mid-carry (step 110) | Folded (step 175) |
|---|---|---|
| ![Start](media/fold-start.png) | ![Mid-carry](media/fold-mid.png) | ![Folded](media/fold-end.png) |

## Current answer

- **Iterative code evolution works on deformable cloth:** Starting from a 1,109-step library built across 8 shorts starts ([E005](experiments/E005-a-library-across-starts.md)), a single `claude-fable-5-2` refinement session ([E006, Job 13](experiments/E006-optimizing-the-inherited-library.md), \$4.04 total) diagnosed three physical failure modes—mirrored wrist roll, slack-limited carry arc height, and one-arm retry—and produced a standalone `python -m work.fold` library that folded **6/6 consecutive starts 100% autonomously in 179–299 steps** (median 179 steps, matching organizer demonstration speed).
- **Zero-shot code generalization works inside the practiced workspace—and fails sharply outside it:** Running Job 13's frozen `work.fold` completely zero-shot (**\$0.00 LLM spend**, 600-step budget, 1 episode/start) on 10 held-out shorts starts ([E006a](experiments/E006a-zero-shot-held-out-shorts.md)) folded **4/10** in 179 steps each—specifically **10/10 (100%)** across practice + held-out starts with `x ≤ -0.017 m` and **0/8 (0%)** at `x ≥ -0.012 m`, exposing the negative-`x` skew of the initial practice starts.
- **Next ([E007](experiments/E007-autoresearch-all-garments.md)):** Clean-slate multi-round autoresearch starting from an empty `work/` across all four LeHome garment categories (`pant_short`, `pant_long`, `top_short`, `top_long`) and full-workspace random poses, using LeHome's in-place garment switching (`env.switch_garment()`), a strict 48-garment Train/Dev/Test split (`splits/`), and a \$0-LLM zero-shot Dev verifier with keep/discard selection.

## Experiments

See [experiments/README.md](experiments/README.md) for the full index.

| ID | Summary | Outcome |
|---|---|---|
| [E001](experiments/E001-rho-agent-on-lehome.md) – [E003b](experiments/E003b-why-the-pinch-fails.md) | Bridge & kinematics setup, demo replay, and diagnosing why top-down pinches miss flat cloth | Identified table-edge scoop grasp geometry |
| [E004](experiments/E004-grasp-hint.md) – [E004b](experiments/E004b-saved-files-new-start.md) | Edge-scoop hint in `TASK.md` + inheriting saved files | First autonomous fold; hardcoded coordinates failed on shifted poses |
| [E005](experiments/E005-a-library-across-starts.md) | Multi-start practice, Git-backed `work/`, and post-session consolidator (`gpt-6.2-sol`, 1,500-step cap) | **8/8 distinct starts folded** (13/14 episodes, median 1,109 steps, \$4.12) |
| [E006](experiments/E006-optimizing-the-inherited-library.md) | Inheriting E005's `work/` under LeHome's 600-step cap (`gpt-6.2-sol` vs `claude-fable-5-2`) | Sol: **0/8** (\$3.23) · **Fable 5.2: 6/8 (6/6 consecutive once fixed)**, 179–299 steps (\$4.04) |
| [E006a](experiments/E006a-zero-shot-held-out-shorts.md) | Zero-shot eval of frozen Job 13 `work.fold` on 10 held-out shorts starts | **4/10 folded** (\$0.00 LLM, 179 steps); `10/10` for `x ≤ -0.017 m`, `0/8` for `x ≥ -0.012 m` |
| [E007](experiments/E007-autoresearch-all-garments.md) | Clean-slate multi-garment autoresearch across all 4 categories + sealed 200-trial Test Set | Implemented & unit-tested; ready to run |

## Repository layout

```text
fold-by-code/
├── README.md        # overview, results, quick start, related work
├── TASK.md          # the agent's task brief and foldkit API reference
├── foldkit/         # Python control client, HTTP bridge, kinematics, scene, eval suite, autoresearch
├── experiments/     # E001..E007 experiment logs and index
├── splits/          # frozen disjoint Train (20), Dev (8 / 32 trials), Test (20 / 200 trials) manifests
├── starts/          # fixed pose sets used in E005 / E006 / E006a
├── scripts/         # SkyPilot submission, simulator observer, practice runner, autoresearch driver
├── sky/             # SkyPilot GCP L4 job specs
├── tests/           # CPU unit tests (34 tests, no Isaac required)
├── notes/           # engineering notes
└── media/           # stills and GIF of autonomous 179-step fold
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
