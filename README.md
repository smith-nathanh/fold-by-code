# fold-by-code

Can a coding agent write a Python program that folds clothes it has never seen? During practice, the agent experiments with two SO-101 robot arms and three cameras in the [LeHome Challenge](https://github.com/lehome-official/lehome-challenge) simulator. At evaluation time, its program runs on its own.

## How the agent controls the robot

![The agent writes Python to send up to 300 steps at once. Each step sets five joint angles and a gripper opening for each arm. The arms fold a sleeve. The agent checks an overhead snapshot to see how the fold turned out, then adjusts the code and tries again.](media/robot-control-loop.png)

During a fold, the program can use the overhead camera and depth image to find a sleeve, plan where to grip it, and send the arms a path to follow. After the move, it can look again to see where the sleeve landed and choose the next move.

During practice, the agent can run two versions of its code on the same shirt in the same starting position and see what changed. It can repeat the comparison with the shirt in several positions, then try the revised code on fresh starts. Between rounds, the agent gets fold success rates on held-out garments to help it decide what to try next.

<details>
<summary>Python controls and practice tools</summary>

- `r.observe()` reads the overhead and wrist cameras, overhead depth, and the measured joint angles for both arms.
- `r.locate()` turns an overhead pixel into a point in 3D. `r.cartesian_path()` uses inverse kinematics to plan a path for the grippers.
- `r.submit()` sends up to 300 steps to Isaac Sim and returns the next observation or the result of the fold. At each step, each arm receives five target joint angles and a target gripper opening.
- `r.compare()` runs two commits on matched placements of the Train garments the agent chooses, then runs the candidate on fresh placements of each.
- `r.coverage()` shows which garments and placements each revision has run on and how those trials ended. `r.budget()` shows how much practice time, episodes, model calls and estimated model budget remain.

The agent builds its program in `work/`. The evaluator runs it with `python -m work.fold`. See the [task brief and Python API](TASK.md) for the full interface.

</details>

## Folds from the simulator

| Long-sleeve top (held-out Dev, zero-shot, 329 steps) | Long trousers (479 steps) |
|---|---|
| ![Autonomous 329-step long-sleeve top fold](media/top-long-fold-329steps.gif) | ![Autonomous 479-step long trousers fold](media/pant-long-fold-479steps.gif) |

## Results and data splits

In [E011](experiments/E011-codex-local.md), Codex started with an empty repository. Its round 2 policy achieved our best Dev score, **30/32 (93.75%)**. We then ran it and Ilia Larchenko's [released policy](https://huggingface.co/IliaLarchenko/lehome_sim) on the same 200 Test placements, with one attempt and up to 600 robot steps per placement.

| Policy | Shorts | Long trousers | Short-sleeved tops | Long-sleeved tops | Test |
|---|---:|---:|---:|---:|---:|
| E011 round 2 | 45/50 | 28/50 | 16/50 | 48/50 | **137/200 (68.5%)** |
| Larchenko BC+RL | 46/50 | 32/50 | 33/50 | 49/50 | **160/200 (80.0%)** |

Short-sleeved tops accounted for 17 of the 23 extra folds. These scores are for our [matched Test comparison](experiments/E011-codex-local.md#matched-test-comparison). The two policies had different training exposure, and the official LeHome evaluation also included private garments.

The 48 public LeHome garments are split by garment identity, with equal numbers from each of the four categories.

| Split | Garments | Starts | How we use it |
|---|---:|---|---|
| [Train](splits/train.json) | 20 | Sampled during practice | The agent develops and tests its policy. |
| [Dev](splits/dev.json) | 8 | 4 per garment (32) | The agent receives feedback between rounds. |
| [Test](splits/test.json) | 20 | 10 per garment (200) | We evaluate the final frozen policy once. |

Test includes 12 garments from LeHome's `Seen` set held out of practice and all 8 public `Unseen` garments. Dev uses the same one-attempt, 600-step limit as Test.

For full experiment write-ups and results, see [experiments/](experiments/README.md).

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

The evaluator keeps its files and logs in a private home directory. Firewall rules block `laundryactor` from cloud metadata and limit local TCP access to the bridge on port 8765. A preflight check runs before practice. Each frozen suite trial runs in a new Linux sandbox with its own home, temporary directories and scratch space.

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
├── tests/           # CPU unit tests (no Isaac required)
├── notes/           # engineering notes
└── media/           # robot control diagram and GIFs of autonomous folds
```

## Quick start

### 1. Run the CPU test suite locally (no GPU / Isaac required)

```bash
uv run --locked python -m unittest discover -s tests -v
```

This exercises the HTTP bridge, in-place multi-garment practice pool & category switching, analytical SO-101 IK & `cartesian_path` interpolation, `eval_suite` sanitization, autoresearch score-history reporting, and split disjointness across all 48 garments.

### 2. Run a cloud practice session or zero-shot evaluation (SkyPilot + GCP L4)

`scripts/submit-practice.py` stages committed code (`git archive HEAD`) and syncs results back to `results/`. Practice defaults to [rho-agent](https://github.com/smith-nathanh/rho-agent). Both the submission script and the autoresearch loop accept `--harness`.

| Harness | Where the coding agent runs | Authentication |
|---|---|---|
| [`codex-local`](#local-codex-with-remote-physics) | Local machine, with the simulator on SkyPilot | Local Codex CLI signed in with ChatGPT |
| `codex` | SkyPilot VM | `OPENAI_API_KEY` |
| `rho-agent`, `claude-code`, `gemini-cli` | SkyPilot VM | Provider API key for the selected model |

For API-backed practice, supply the provider key through the environment, a local `.env`, or `--env-file`. You can also provide a custom command with `--harness custom --harness-cmd '…'`.

**The following examples submit live GPU jobs.** For a local plan only, skip to [Local Codex with remote physics](#local-codex-with-remote-physics).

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

The loop prints where each round's `work/` is and which round scored best. `<run>/current` always holds the latest round's policy. Every session continues from the one before it and is told each earlier round's Dev score. Nothing is promoted or discarded automatically.

### Varying Train garments

The 20 Train garments use 14 distinct starting meshes. The five short-sleeved tops share two shapes, as do the five pairs of shorts. Add `--train-variation shape` to a pool practice or autoresearch command to vary garment proportions, size, placement and appearance. Use `--train-variation pose` for the same treatment with the original proportions. Both modes are experimental and off by default. Demonstrations, Dev and Test use the original assets.

The researcher can also [generate variations from recorded depth](TASK.md#train-variation-and-recognition-checks) without spending simulator episodes. See the [Train variation notes](notes/train-variation.md) for the ranges, scoring checks and local validation.

### Practice and evaluation budgets

`scripts/autoresearch.py` has independent `--train-budget` and `--dev-budget` limits, both defaulting to 600 actions per episode. Its legacy `--budget` flag affects Train only. For a single job, `scripts/submit-practice.py --budget` sets that job's limit. A `codex-local` round allows 142 minutes of Codex time across all attempts, excluding setup, transfers and Dev scoring.

Every allocated Train episode still costs one slot. See `practice-*/train-summary.json` for a session and `<run>/round-NN-train.json` for a round, including resumed local sessions.

| Counter | Meaning |
|---|---|
| `observation_only_resets` | The simulator produced the starting frame, then reset before any robot action. |
| `physical_attempts` | At least one robot action was issued, including partial attempts and demo replays. |
| `other_zero_step_episodes` | All other slots without an issued action, including pre-frame failures. |
| `unique_placements` | Distinct combinations of garment, variation and initial placement with actions. Repeats count once. The task seed stands in for a missing pose. |

The report also flags unfinished episodes and missing evidence. Incomplete logs can give a lower bound on issued actions. A Dev suite records the actual action limit in `suite-summary.json`. Each policy invocation gets a single-trial view of the robot, an empty history, a read-only policy and fresh writable storage. Only the evaluator retains the complete trial sequence.

### Local Codex with remote physics

With `--harness codex-local`, `codex exec` runs on your machine using your ChatGPT login. Codex writes and tests the policy directly during Train. The simulator and policy repository stay on the SkyPilot VM. Dev runs the frozen Python program independently.

Use a current Codex CLI signed in with ChatGPT, SSH, rsync and a configured SkyPilot environment. Run `uv sync --locked` from the repository root, then preview a round with a fresh run directory.

```sh
uv run --locked python scripts/autoresearch.py --dry-run \
  --harness codex-local --run-dir results/my-codex-run \
  --train-split splits/train.json --dev-split splits/dev.json \
  --episodes 48 --max-rounds 1
```

Remove `--dry-run` to launch. Practice uses your Codex allowance and both phases incur GPU charges. To continue after round 1, reuse the run directory and set `--max-rounds 2`.

<details>
<summary>Local sandbox and remote tools</summary>

Local shell commands run in temporary scratch space with network access disabled. They can read the Python runtime, project virtual environment, minimal system files and downloaded snapshots. A separate trusted [MCP adapter](foldkit/local_tools.py) handles SSH without forwarding the SSH agent. It exposes four tools to Codex.

| Tool | What it does |
|---|---|
| `practice` | Run a shell command in the isolated Train workspace on the VM |
| `image` | Inspect a remote camera image |
| `download` | Copy a remote file into a read-only local snapshot |
| `upload` | Send a local file to the matching remote path under `work/` or `scratch/` |

Only the remote `work/` policy is eligible for evaluation. The launcher discards local scratch when the session ends.

</details>

### Experiment data

Pool practice writes a separate `experience/` beside each returned `work/`. The round runner stages previous Train archives for practice, including recorded attempts from interrupted sessions. Keep downloaded result directories in place. For a standalone practice launch, pass `--experience <practice-dir>/experience` once per archive. Older runs without these files still work. The archives contain private Train start recipes and camera data. Keep them outside Git and the actor workspace. Each additional archive adds disk and upload cost. The launcher ships committed sources via `git archive HEAD`.

For local inspection use `from foldkit.experience import Dataset` and `Dataset.open(path_to_experience)`. The [Train data guide](TASK.md#persistent-train-data-and-offline-analysis) covers sampling, label timing, split semantics, physical coverage and replay. Camera data is loaded lazily. The bridge keeps the actual start recipes private and resolves replay IDs against the active pool.

The suite named `dev` records diagnostics in `suite-summary.json`, renders them in `dev-output.md` and creates `DEV_FRAMES/` contact sheets for failures. Autoresearch transfers these to the next practice workspace. The evaluation policy receives neither the Train archive nor Dev feedback. No launch or scoring budget changes are required.

During practice, a garment change that produces no first frame for 120 seconds triggers a simulator restart on the same placement. Once a usable episode finishes, the next interruption gets a fresh allowance of three restarts. If practice ends because the simulator cannot recover, the loop scores the saved library, records the interruption and stops before starting another paid round.

During evaluation, completed trials keep their outcomes. The verifier retries an interrupted start and publishes the final score once every scheduled start has an outcome. If recovery fails, `suite-progress.json` records how far it got. Rerunning the experiment command resumes the pending Dev evaluation with the saved policy and incurs no additional practice spend for that round.

The simulator uses the pinned LeHome fork revision `5ea947ed83abf414180f4c503dbb31b9d6aa39f8` inside [IliaLarchenko/lehome_solution](https://github.com/IliaLarchenko/lehome_solution) (`ca73828d82b61ad6cf60a0069f67892359a902d7`).

## Related work

- **LeHome Challenge & BC+RL baseline.** Ilia Larchenko's [winning policy](https://ilialarchenko.com/projects/lehome2026/#results) scored 79.63% on the official [LeHome Challenge](https://github.com/lehome-official/lehome-challenge) evaluation, with 93.5% on shorts, 80.5% on long pants, 74.5% on long-sleeved tops and 70.0% on short-sleeved tops. We used the released [code](https://github.com/IliaLarchenko/lehome_solution) and [checkpoint](https://huggingface.co/IliaLarchenko/lehome_sim) for our [Test comparison](#results-and-data-splits).
- **Robot-use & coding agents as robot controllers:** [OpenRUA](https://github.com/terminalworld/OpenRUA) (*Robot-Use Agents Are Zero-Shot Visuomotor Policies*), [Embodied First Exam (EFE)](https://github.com/mll-lab-nu/embodied-first-exam), and [Robocurve's Codex vs. Inspect Robots comparison](https://robocurve.org/blog/codex-vs-inspect-robots/), which explore giving terminal coding agents direct camera/depth file access and Python robot control rather than single-action tool calls.
- **Iterative code-as-policy & agentic skill synthesis:** Related research exploring LLMs writing, debugging, and evolving executable robot control code across trials includes ASPIRE, SEAR, HexaShell, and Apple's AMP.
