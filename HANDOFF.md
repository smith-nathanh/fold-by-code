# LeHome simulation handoff

Can rho-agent fold a garment as reliably as Ilia Larchenko’s specialist policy? A second question is whether files the agent saved during practice help a fresh rho-agent session fold an unfamiliar garment. The local terminal client and remote-policy bridge have passed CPU protocol tests. The next checkpoint is one approved Isaac Sim smoke episode. See the [current implementation and commands](README.md). Wait for Nathan’s go-ahead before launching cloud jobs.

## 1. Use Ilia’s published result as the first reference

Ilia won the simulation round with **79.63% overall success** across four garment classes and **74.5% on long-sleeved tops**. The official evaluation included seen and unseen garments. The initial local configuration selects public unseen long tops, so 74.5% is a reference for that class and the splits still differ. [Official-round breakdown](https://ilialarchenko.com/projects/lehome2026/#results) · [Project notes on Ilia’s policy](references/ilia-larchenko-lehome.md)

Use his published numbers immediately. Run the released **simulation checkpoint** only if a setup check or a head-to-head measurement on our particular garments is useful. His evaluation script launches the policy server and Isaac Sim workers and records results. The prepared smoke job runs one episode per selected garment. For a claim of matching the policy on our split, evaluate both controllers on the same garment IDs, initial states, action budget, and success criterion. Report successes out of attempts and uncertainty. Retraining and full leaderboard reproduction are outside the initial comparison. [Checkpoint](https://huggingface.co/IliaLarchenko/lehome_sim) · [Upstream runner](https://github.com/IliaLarchenko/lehome_solution#2-rollout-worker--evaluation) · [Local setup](README.md) · [Prepared invocation](scripts/evaluate-lehome.sh)

## 2. Reuse the E011 terminal-control pattern

In E011, rho-agent with GPT-6.1 Sol ran Python in a Harbor terminal and imported `Robot` from `rcb_client`. The saved battery-swap trajectory contains calls to `r.spec()`, `r.get_obs()`, `r.ik()`, and `r.submit()`. The run scored 21/39 on the evaluated non-ESE tasks. E011 is evidence that the actor can drive a simulator this way. LeHome requires its own connection. [E011 experiment report, pinned revision](https://github.com/smith-nathanh/rho-agent/blob/fa1d388/experiments/E011-efe-cpu-standard-sol/README.md)

To inspect the actual agent commands on Nate’s Mac, open the trajectory under `~/proj/rho-agent/jobs/e011-dexhand/2026-11-20__22-25-07/dexhand-remote-battery-swap-i00__JbJPCok/agent/trajectory.json`. To read the report from another branch, run `git -C ~/proj/rho-agent show fa1d388:experiments/E011-efe-cpu-standard-sol/README.md`.

1. Trace one observation and one action in Ilia’s upstream `scripts/run_eval.py` and the worker it starts. Verify camera names, joint ordering, units, absolute versus relative commands, chunk execution, and episode termination. The checked implementation and wire-format test are documented in the README.
2. Expose the existing worker to terminal Python. Start with the three camera views, both arms’ joint and gripper state, and a way to submit a short sequence of joint targets and observe the result. Keep LeHome’s reset, physics, and final scorer. The actor decides when to look or regrasp. Inspect Robots and EFE itself are optional here.
3. Let rho-agent save whatever files it finds useful across practice trials. Freeze those files and compare fresh sessions with and without them on identical held-out starts. Record completed folds, elapsed time, model calls, and cost. The separate meta-agent is deferred. [Research idea](laundry-agent-ideas.md)

## First agent evaluation

Use the 12-step scripted wrist check to verify the connection and frames. Before spending model calls on folds, validate the implemented Robot.ik displacement planner on both arms in Isaac. Compare measured gripper-frame displacement against the commanded offset after settling. The CPU tests use the calibrated URDF; Isaac loads a USD articulation. Give that same tool to both agent conditions. The primary question is whether files carried forward from practice improve fresh held-out sessions. A raw-joint-only arm would answer a separate question.

Start baseline calibration with the released runner's 600-action cap and record the first successful step and any timeouts for each practice start. The pinned simulator configuration uses a 1/90-second physics step and decimation 1. Dataset playback uses a 30 FPS convention. Record executed steps, simulated time and wall time separately. Choose and freeze the comparison budget before held-out runs.

Pair garment ID, release, initial pose, augmentation, action budget and scorer across all controllers. Keep model, prompts, shared motion tools and inference limits fixed across the two rho-agent conditions. Use a fresh simulator process for each seed and verify the reset record for each pair. Use a shared start snapshot if the same seed produces different starts. Keep the source copy of practice files frozen and prevent writes from carrying over to the next trial.

Report paired binary successes over all attempts, separately identifying infrastructure failures. For failed folds, inspect the per-condition checks and distances in the evaluator JSONL alongside available camera frames. The bridge omits these fields from actor observations. The simulator uses a private per-episode URL. Keep its URL file, evaluator logs and simulator process outside the actor sandbox. For a reported run verify this from the actual actor account/container. Include camera/model time and cost when comparing efficiency.
