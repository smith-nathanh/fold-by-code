# How Ilia Larchenko taught two SO-101 arms to fold clothes

**LeHome Challenge, ICRA 2026.** Larchenko started with a policy that could imitate a successful fold. In simulation, he let it try thousands of folds and gave more training weight to movements that improved its odds of finishing. On real hardware, he took control when it started to fail, demonstrated a correction, and trained on those interventions. The simulation policy won its round. The adapted physical policy placed second. [Technical report, v3](https://arxiv.org/pdf/2606.27163v3) · [Author’s illustrated walkthrough and videos](https://ilialarchenko.com/projects/lehome2026/) · [Official leaderboard](https://lehome-challenge.com/2026/)

## What the robot saw and controlled

Each trial began with **one garment lying flat on a table**. It could be a long- or short-sleeved top, long pants, or shorts. Its category was hidden. One overhead RGB camera and two wrist RGB cameras supplied images, and the controller read the positions of both arms and grippers. Each arm contributed five arm joints and one gripper channel. The recorded control rates were 30 Hz in simulation and 20 Hz on hardware. The overhead camera also provided depth, but the policy used RGB. [Report §1.1](https://arxiv.org/pdf/2606.27163v3#page=1)

The controller descended from π₀.₅ through the team’s earlier BEHAVIOR-1K policy. A frozen SigLIP image encoder feeds a Gemma-2B transformer. A smaller Gemma-300M action model uses flow matching to turn a noise sample into **30 successive 12-dimensional action targets**, represented as offsets from the current joint state. All four garment categories share the same network. The model classifies the garment at the start, then reuses that prediction throughout the episode. This specialized controller runs without a language prompt. [Report §§4–5](https://arxiv.org/pdf/2606.27163v3#page=7)

**What a decision looks like.** Suppose the left gripper is about to fold a sleeve. In the simulation system, the model can propose several trajectories from the same camera views. An action-conditioned prediction estimates which trajectory most improves the chance of success. The robot executes the first few steps of the selected trajectory, looks again, and replans. A small overlap with the previous plan smooths the transition. Thus a one-second prediction horizon at 30 Hz still allows corrections several times per second. [Walkthrough, inference-time optimization](https://ilialarchenko.com/projects/lehome2026/) · [Report §7](https://arxiv.org/pdf/2606.27163v3#page=14)

## How a simulation rollout becomes a training example

| Step | What happens | Why it matters |
|---|---|---|
| 1. Learn an initial fold | Behavior cloning on successful scripted demonstrations teaches the action model to reproduce feasible arm trajectories. | The policy can already produce occasional successful folds when autonomous collection begins. |
| 2. Attempt folds | Isaac Sim workers collect trajectories from successive policy checkpoints. They try random and difficult garments and revisit saved states. | The dataset now contains slips, near misses and successes under the policy’s own control. |
| 3. Measure progress | The simulator knows distances between designated garment landmarks. Intermediate conditions earn credit during a fold. If the garment ultimately fails the official test, previously awarded credit is withdrawn. | Credit can locate a good first sleeve fold while keeping total episode reward aligned with binary success. |
| 4. Estimate advantage | Auxiliary heads predict eventual success and current completion. A generalized advantage estimation (GAE) backward pass combines changes in the predictions with observed rewards. Older trajectories rely increasingly on their outcome relative to comparable garments. | Two frames from the same failed episode can teach different lessons. Actions leading up to a good first fold and actions that subsequently pull it apart can receive different priorities. |
| 5. Update the action model | Advantage-weighted regression (AWR) samples a rollout frame with probability proportional to `exp(clip(advantage, -2, 2))`. A second mechanism, based on RECAP, conditions action generation on a learned positive-advantage signal. | AWR changes which examples occupy the batch. Conditioning lets the deployed model request the behavior associated with favorable actions. The flow-matching action loss remains an ordinary unweighted squared error on sampled examples. |

The training fork records geometric information for supervision. The competition policy has to infer the garment and its state from its normal observations. For example, training teaches an auxiliary head to predict landmark distances from images so the policy can learn about fold geometry without receiving the true garment mesh at deployment. [Training workflow and simulator fork](https://github.com/IliaLarchenko/lehome_solution) · [Author’s explanation](https://ilialarchenko.com/projects/lehome2026/) · [Report §§2, 5–6](https://arxiv.org/pdf/2606.27163v3#page=3)

A trainer running on one H200 published new checkpoints through the Hugging Face Hub. Rollout machines, mostly using RTX PRO 6000 hardware, fetched a recent checkpoint and returned episodes while training continued. The final retained pool held about **12,500 autonomous episodes and 4.3 million frames**. The author generated more trajectories over the run and pruned older data. Simulation teleoperation could resume saved failures, but Larchenko found it difficult and credited the sim work mainly with improving first attempts. [Simulation checkpoint](https://huggingface.co/IliaLarchenko/lehome_sim) · [Report §§2–3, 8.2](https://arxiv.org/pdf/2606.27163v3#page=17)

During rollout collection, Thompson sampling explored execution length, candidate count, guidance strength and other settings. Successful settings became more likely to recur for that garment type. The author found that executing roughly **five actions before replanning** and scoring **two or three candidate chunks** worked well. Those observations came from a tuning loop in which several settings varied together. [Walkthrough and tuning plots](https://ilialarchenko.com/projects/lehome2026/)

## What changed on the physical robot

Larchenko initialized the real policy from an **earlier strong simulator checkpoint** because later checkpoints had become sensitive to rendering details. He retained action prediction, garment classification and completion prediction as training objectives. The physical controller generated one action chunk at a time. Simulator-derived keypoint supervision, advantage guidance and Q-based candidate ranking were left out of this deployment. [Real policy card](https://huggingface.co/IliaLarchenko/lehome_real) · [Report §9.5](https://arxiv.org/pdf/2606.27163v3#page=19)

| Fine-tuning source | Episodes | Target batch share |
|---|---:|---:|
| Organizer demonstrations on physical hardware | 500 | 60% |
| Larchenko’s own physical teleoperation and takeover sessions | 792 | 30% |
| Successful simulation replays with augmentation | 1,723 | 10% |

The percentages describe sampling during training. The organizer data had the largest weight because its setup resembled the target rig. Larchenko aligned the cameras by driving his arms to a recorded pose and overlaying his camera feeds on the organizer’s reference images. He also varied camera placement and lighting, augmented individual views, and resampled trajectories so differences in operators’ movement speeds would have less influence on the action targets. [Organizer real dataset](https://huggingface.co/datasets/lehome/dataset_challenge_real) · [Walkthrough, sim to real](https://ilialarchenko.com/projects/lehome2026/) · [Report §§9.6–9.9](https://arxiv.org/pdf/2606.27163v3#page=19)

**How the robot learned a recovery.** During an autonomous fold, Larchenko could take over using two leader arms, correct a bad grasp, and return control. Each recorded frame identifies who was driving. Training gave the corrective human movements the highest weight. The weight on the robot’s own actions tapered to zero in the five seconds leading into an intervention. This is DAgger-style data aggregation followed by weighted behavior cloning. The takeover identifies a failure even when no physical sensor can grade the fold. [Real collection workflow](https://github.com/IliaLarchenko/lehome_solution#3-real-robot--dagger-runner) · [Report §9.10](https://arxiv.org/pdf/2606.27163v3#page=22)

## How to interpret the results

| Evaluation | Result | Scoring protocol |
|---|---:|---|
| Isaac Sim | **79.63%**, first of 62 | 80 garment instances × 10 trials. Every geometric condition had to pass. Success by category was 74.5% for long-sleeved tops, 70.0% for short-sleeved tops, 80.5% for long pants and 93.5% for shorts. |
| Physical final | **865 / 1,080 points**, second place | Human judges scored completion and fold quality, with partial credit and a 50% bonus for unseen garments. First place earned 895 points. |

The sim test included 40 garments with organizer demonstrations and 40 without them. Eight of those 40 unseen garments were public during development and the remaining 32 stayed private. A public checkpoint evaluation can test the released garments. The competition scores measure the integrated submission, and the author reports few controlled ablations of the individual techniques. [Official leaderboard](https://lehome-challenge.com/2026/) · [Report §§8–9](https://arxiv.org/pdf/2606.27163v3#page=17)

## Reuse on a laundry table

**The reusable unit is the fold of an individual garment.** For a basket-to-stack system, a separate evaluation should measure whether the robot can extract exactly one item, spread and orient it well enough for the folding policy, and move the result to the stack. A useful first interface test would compare the same checkpoint on manually prepared shirts and on shirts spread by an upstream policy. The difference measures how much performance is lost at that handoff. The physical final used children’s clothing to fit the reach of the SO-101 arms. [Challenge setup and real examples](https://ilialarchenko.com/projects/lehome2026/)

| What to reuse | Where to start |
|---|---|
| Run the released folding policy in simulation | Download the [sim weights](https://huggingface.co/IliaLarchenko/lehome_sim). The [evaluation instructions](https://github.com/IliaLarchenko/lehome_solution#2-rollout-worker--evaluation) use `scripts/run_eval.py` with `pi_modified_bc_rl`. The `--metrics_only` option skips recording trajectories and videos. |
| Inspect or repeat simulation training | Start with the [organizer demonstrations](https://huggingface.co/datasets/lehome/dataset_challenge_merged), `configs/rl_pipeline_sim.yaml`, and `scripts/run_rl_pipeline.py`. The trainer and rollout worker can run independently. [Distributed training instructions](https://github.com/IliaLarchenko/lehome_solution#1-distributed-rl-pipeline-sim-training) |
| Adapt the physical policy | Start with the [real weights](https://huggingface.co/IliaLarchenko/lehome_real) and `pi_modified_real_bc`. The [hardware instructions](https://github.com/IliaLarchenko/lehome_solution#3-real-robot--dagger-runner) document port and camera mappings, the calibration overlay and the takeover recorder. The author's rig used two followers 46 cm apart, an overhead camera about 65 cm above the table, and two wrist cameras. |
| Inspect physical fine-tuning | `configs/train_real_bc.yaml` configures the sampling mix. The [real training instructions](https://github.com/IliaLarchenko/lehome_solution#training-on-real-data) cover normalization, tokenizer preparation and the training command. |

The public repository includes the author’s refactoring after the competition. The entry points above follow its documentation. This reference does not include an independently reproduced score.

## First simulator experiment without hardware

Use the Mac as the client and one Ubuntu RTX machine as the host. Larchenko used RTX PRO 6000 GPUs for most rollouts. His full setup budgets 500+ GB for datasets and checkpoints. After completing the repository setup and downloading the sim checkpoint to the path below, run one worker and one episode per public held-out long-sleeved top. Keeping video enabled lets you compare the geometric score with the actual grasp and fold. [Installation and evaluation](https://github.com/IliaLarchenko/lehome_solution#setup) · [Isaac Sim 5.1 requirements](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html)

```bash
uv run python scripts/run_eval.py \
  --checkpoint_dir outputs/checkpoints/lehome_sim \
  --config_name pi_modified_bc_rl \
  --garment_types top_long \
  --num_workers 1 --num_episodes 1 --no_wandb
```

Inspect the videos and success metrics under `outputs/eval_videos/`. Once the baseline works, repeat on the same public garments and initial states at two replanning intervals, for example five actions and the full 30-action chunk. Hold the checkpoint and remaining inference settings fixed. Compare paired successes, time to completion and examples where the gripper missed or lost a sleeve. This is a proposed experiment. The one-episode smoke test only verifies that the rollout and recording work.
