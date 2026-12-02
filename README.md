# Laundry bot

Train and evaluate a two-arm policy that can eventually extract one garment, spread it, fold it, and place it on a stack. The first reproducible target is a fold from a single flat garment in the LeHome simulator. No physical arms are required.

The latest result is [E006a: zero-shot evaluation of `work.fold` on held-out shorts starts](E006a-zero-shot-held-out-shorts.md), where running Job 13's frozen `work.fold` completely zero-shot ($0.00 model spend, 1 episode/start, 600-step budget) folded **4 of 10** held-out starts (3/9 virgin starts) in **179 steps each** and exposed a razor-sharp spatial boundary (`10/10` at `x ≤ -0.017 m` vs. `0/8` at `x ≥ -0.012 m`). It follows [E006: optimizing the inherited library under 600 steps](E006-optimizing-the-inherited-library.md), where inheriting E005's `work/` repo under LeHome's 600-step cap yielded **0/8** folds with `gpt-6.2-sol` (Job 12), while a paired **Claude Fable 5.2** run (Job 13, medium reasoning, $4.04 total) diagnosed the physical root causes and folded **6 of 8 starts—6 of 6 consecutively once fixed—100% autonomously in 179–299 steps** (median 179 steps, matching organizer demonstration speed). It follows [E005: a library that works across starts](E005-a-library-across-starts.md), where the agent folded all 8 of 8 distinct shorts starts in one session (13 of 14 episodes, $4.12 total) under a 1,500-step budget. It follows [E004b: the saved files on a different start](E004b-saved-files-new-start.md), where the agent did not fold from a moved garment. It follows [E004a: starting from the files of the session that folded](E004a-starting-from-the-fold.md), where a fresh session repeated the fold in one episode. It follows [E004: a grasp hint](E004-grasp-hint.md), where the agent folded the shorts for the first time. That follows [E003b: why the agent's pinch fails](E003b-why-the-pinch-fails.md), which follows [E003a: replaying demonstrations](E003a-replaying-demonstrations.md), which follows [E003: a simpler garment](E003-shorts.md). Before it came [E002a: starting from saved files](E002a-starting-from-saved-files.md), which follows [E002: practice with resets and grasp feedback](E002-practice-with-resets-and-grasp-feedback.md). The design decisions and the first run are in [E001: rho-agent folding a garment in LeHome](E001-rho-agent-on-lehome.md).

## Local checkpoint

The first controller is a Python client that rho-agent can call from successive terminal commands, as in EFE E011. Ilia’s released specialist is the policy baseline. His fork supplies the simulator interface for both experiments. The checked simulator revision is `5ea947ed83abf414180f4c503dbb31b9d6aa39f8` in solution revision `ca73828d82b61ad6cf60a0069f67892359a902d7`. [Remote control loop](https://github.com/IliaLarchenko/lehome-challenge/blob/5ea947ed83abf414180f4c503dbb31b9d6aa39f8/scripts/utils/remote_loop.py)

| Component | What it does |
|---|---|
| LeHome remote policy | Posts a reset, then sends camera pixels and joint state and waits for an action at every step. LeHome applies the targets and checks the garment. |
| Local bridge | Pauses for the actor, serves the three cameras and joint state, and returns one queued 12-angle target to each simulator request. A LeHome success ends even a partially executed chunk. |
| rho-agent | Runs Python from a fresh working directory, inspects PNGs, submits targets, and chooses what to save during practice. |

Run the CPU suite from this directory with `uv run --locked python -m unittest discover -s tests -v`. It exercises real localhost HTTP with synthetic observations, a success midway through a chunk, stale and malformed commands, the budget and a timeout. An additional check uses the pinned fork's actual RemotePolicy serializer and HTTP implementation. Given a checkout and NumPy, run `uv run --with numpy python -m tests.upstream_contract /path/to/lehome-challenge`. Neither test requires Isaac.

### One agent episode after GPU approval

Use three terminals on the prepared host. Start the bridge in the project directory first. These examples pick a seen long top and seed 0 for plumbing checks. Use a fresh log name for each attempt.

```bash
uv run --locked python -m laundry_robot.bridge --garment Top_Long_Seen_0 --seed 0 --budget 600 --log "$HOME/laundry-evaluator/smoke-001.jsonl"
```

In the second terminal run `bash scripts/run-agent-sim.sh "$HOME/laundry-evaluator/smoke-001.jsonl.sim-url"` from this directory. This invokes the upstream challenge interpreter with cameras enabled. The upstream replay uses the CPU tensor device alongside the Isaac renderer. It still requires a simulator-capable host. The launcher reads the garment, class, seed and action budget from the bridge before Isaac starts. The provisional default of 600 actions matches the released evaluation script. The launcher reserves one extra observation so the bridge can log diagnostics after the final allowed action.

For the first simulator check, use the third terminal to observe, save a camera PNG, submit one current-pose target, and inspect the returned frame and joint state. For this smoke only, use a one-step chunk with a budget of at least two so the next frame is available. Then start a fresh episode for the actor. The bridge serves one episode per invocation and stays up to report its terminal result until interrupted.

```bash
mkdir -p results
bash scripts/prepare-actor.sh results/practice-001
cd results/practice-001
uv sync --locked
rho-agent main "Read TASK.md and fold the garment. This is a practice trial."
```

For later trials, pass a previous trial’s `work/` directory as the second argument to `prepare-actor.sh`. Omit it for a fresh start. For held-out evaluation, use a fresh rho-agent session and a copy of the same frozen practice files for each garment. The workspace must be able to reach the simulator bridge on localhost. Only the simulator receives a private per-run URL. For a reported trial, run the actor in a separate user or container with access only to its workspace and the actor endpoint. Keep the evaluator logs, private URL file and simulator process inaccessible to the actor.

The JSONL records garment, seed, submitted chunks, elapsed time, targets issued, and termination reason. Only LeHome's success callback marks success. Treat a timeout, incomplete log or disconnected simulator as an infrastructure outcome when reviewing trials. Record the rho-agent transcript separately for model calls and cost. A camera PNG represents the latest render on that sensor's cadence. Confirm wrist refresh timing in Isaac before treating a post-gripper frame as evidence of pickup.

## First GCP run

This is a prepared, unexecuted SkyPilot task. Work from the project root on the Mac. The existing SkyPilot GCP identity and quota will be used when you choose to launch. The template requests one G2 L4 with 16 vCPUs and 600 GB of disk. Use an Ubuntu GPU image with a working NVIDIA driver and Vulkan stack compatible with Isaac Sim 5.1. Confirm the resolved SkyPilot image and driver before a long run. The upstream setup installs system packages with sudo on the VM. An L4 sharing memory between the renderer and policy is an unverified cost-saving configuration. The upstream author used RTX PRO 6000 GPUs for most rollouts. If the single worker exhausts VRAM, try GCP G4 (the full-GPU instance is g4-standard-48) after checking SkyPilot catalog support and quota. An H100 suits later policy training. Isaac Sim 5.1 requires RT cores for rendering.

When ready, preview the resource request and then optionally launch:

```bash
sky launch --dryrun -c laundry-sim sky/lehome-smoke.yaml
sky launch -c laundry-sim -i 10 sky/lehome-smoke.yaml
```

The idle timeout requests autostop. A stopped VM retains disk charges. Before tearing down the cluster, copy the results and revision records. The clone and checkpoint stay on the VM across stops. Local workdir sync contains only this project's small files. Weights, upstream source, and training datasets are absent from the starter project.

```bash
mkdir -p results
rsync -av laundry-sim:laundry-work/lehome_solution/outputs/eval_videos/ results/
rsync -av 'laundry-sim:laundry-work/*revision*.txt' results/
```

Read the summary, then inspect a success and any failure on video. One episode per available held-out long-sleeved top is a smoke test. It cannot estimate the official all-garment success rate. The upstream runner chooses the public unseen set by default. The setup records the upstream Git commit, submodule commits and HF checkpoint revision on first setup. Preserve these with the videos before comparing experiments. Code and assets must be fetched from the VM on first use. Simulator assets come from the current upstream asset release. Pin that release before publishing a benchmark.

[Training data and experiment design](DATA.md) · [Larchenko solution breakdown](references/ilia-larchenko-lehome.md) · [Robotics benchmarks](references/robotics-benchmarks.md)

[Upstream setup and evaluation](https://github.com/IliaLarchenko/lehome_solution) · [Isaac Sim requirements](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html) · [GCP machine specifications](https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines) · [SkyPilot task reference](https://docs.skypilot.ai/en/latest/reference/yaml-spec.html)

### Scripted motion check on GCP

The dedicated SkyPilot task is `sky/lehome-motion.yaml`. It skips the specialist checkpoint download and runs one 12-step, seed-0 episode with a seen shirt. It holds the initial pose, then offsets the left wrist roll by 0.12 radians. Each observation and its next command are saved alongside three PNGs under `~/laundry-work/results/motion-*` on the VM. Inspect the signed wrist response and camera sequence. Episode completion alone tests the connection. Pixel changes can help identify visible lag but do not establish sensor exposure timestamps. After approval, launch from this project with `sky launch -c laundry-motion -i 10 sky/lehome-motion.yaml`, then retrieve the output before cluster teardown.
