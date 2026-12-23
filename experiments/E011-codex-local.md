# E011 — Codex on the Mac, simulation on SkyPilot

On December 14, 2026, the round 2 policy folded **30/32 (93.75%) on Dev** and **137/200 (68.5%) on Test**. It generalized best to long-sleeved tops and shorts. Short-sleeved tops and long trousers accounted for 56 of the 63 Test misses.

## Dev results

Round 1 started from an empty repository. Round 2 inherited the verified snapshot `64ea789`, its Git history, Train recordings, the Dev report and images of all four misses. The verifier ran each frozen policy on the same eight Dev garments with four starts per garment and one attempt per start. Medians include successful folds only.

| Category | Round 1 folds | Round 2 folds | Round 1 median steps | Round 2 median steps |
|---|---:|---:|---:|---:|
| Shorts | 8/8 | 8/8 | 149 | 149 |
| Long trousers | 8/8 | 8/8 | 329 | 329 |
| Short-sleeved tops | 6/8 | 6/8 | 494 | 389 |
| Long-sleeved tops | 6/8 | 8/8 | 419 | 359 |
| **Overall** | **28/32** | **30/32** | **389** | **359** |

**More shirts folded on the first pass.** The policy's own markers show 20 first-pass folds and 8 after a correction in round 1, then 28 and 2 in round 2. Both round 2 saves were long trousers. All 14 successful shirts finished on the initial sequence, up from 7 of 12 in round 1. Corrections happened within the same 600-step episode.

**The short-sleeved score hides a tradeoff.** Matching by garment and seed, round 2 picked up both long-sleeved misses and one short-sleeved miss, but lost a previously successful short-sleeved start. All 11 shirts folded in both rounds finished 30–180 steps faster in round 2. Both remaining misses reached 600 steps with the hem still too narrow. Neither round recorded a simulator instability or execution error on Dev.

[E010's best round](E010-fable-from-scratch.md) folded 25/32 on this suite with a median of 239 steps. E011 succeeded on five more starts with a higher median of 359 steps. Both the researcher and harness changed between experiments. Within E011, round 2 used round 1 Dev feedback and changed several motions together, so the comparison cannot isolate the effect of any single edit.

## Test results

SkyPilot job 8 ran the frozen round 2 policy once on each of the [200 Test starts](../splits/test.json), with a 600-step limit. All 20 garments were held out of both Train and Dev. The `Seen` and `Unseen` columns use LeHome's labels for whether the organizers released demonstrations. E011 used demonstrations only from Train.

| Category | Held-back Seen | Public Unseen | Total | Success rate | Step limit | Simulator instability |
|---|---:|---:|---:|---:|---:|---:|
| Shorts | 30/30 | 15/20 | 45/50 | 90% | 4 | 1 |
| Long trousers | 15/30 | 13/20 | 28/50 | 56% | 22 | 0 |
| Short-sleeved tops | 9/30 | 7/20 | 16/50 | 32% | 21 | 13 |
| Long-sleeved tops | 29/30 | 19/20 | 48/50 | 96% | 2 | 0 |
| **Overall** | **83/120** | **54/80** | **137/200** | **68.5%** | **49** | **14** |

The median successful fold took 359 steps. All 14 simulator instabilities counted as misses. The verifier recorded zero execution errors.

**What Dev missed.** The controller identified the category correctly on all 32 Dev starts. On Test it classified 21 of 50 short-sleeved tops as shorts and ran the shorts routine. That included all ten starts on each of two held-back `Seen` shirts. The third held-back shirt passed 9/10. The controller also misclassified one pair of long trousers. All 22 misclassified starts failed. Among the 49 correctly classified long-trouser starts, 21 still reached the step limit.

Dev covered two garments per category and supplied feedback between rounds. The gap shows how much performance varied by garment. These results alone cannot separate the effects of garment selection, starting poses and repeated Dev feedback.

## Matched Test comparison

On December 15, 2026, SkyPilot job 9 ran Ilia Larchenko's [released BC+RL checkpoint](https://huggingface.co/IliaLarchenko/lehome_sim/tree/79dcf9e5153c88a56186419d8c71654e50311c15) on E011's Test suite. The simulator logs confirmed identical starting poses for all 200 garment and seed pairs. Both policies had one attempt per start, the same scorer and a 600-step limit.

| Category | E011 round 2 | Larchenko | Difference in folds | E011 median steps | Larchenko median steps |
|---|---:|---:|---:|---:|---:|
| Shorts | 45/50 | 46/50 | +1 | 149 | 119 |
| Long trousers | 28/50 | 32/50 | +4 | 329 | 239 |
| Short-sleeved tops | 16/50 | 33/50 | +17 | 359 | 299 |
| Long-sleeved tops | 48/50 | 49/50 | +1 | 359 | 299 |
| **Overall** | **137/200 (68.5%)** | **160/200 (80.0%)** | **+23** | **359** | **269** |

Larchenko's policy led by **11.5 percentage points**. Both policies folded 122 starts, Larchenko alone folded 38, E011 alone folded 15 and neither folded 25. Medians include each policy's successful folds. All 40 of Larchenko's misses reached the step limit. The verifier recorded no simulator instabilities or execution errors for that policy.

**Short-sleeved tops accounted for 17 of the 23 extra folds.** Larchenko's policy folded 12 of the 21 shirts E011 classified as shorts. On the other 29 shirts it folded 21, compared with E011's 16. These runs cannot tell us how many folds E011 would have completed with the correct category.

**What each policy saw.** The adapter passed three RGB camera views and 12 joint positions to the [released inference code](https://github.com/IliaLarchenko/lehome_solution/tree/ca73828d82b61ad6cf60a0069f67892359a902d7). E011 also used overhead depth. Neither policy received the garment label. The [upstream evaluation worker](https://github.com/IliaLarchenko/lehome_solution/blob/ca73828d82b61ad6cf60a0069f67892359a902d7/scripts/eval_worker.py#L883-L912) uses the simulator's category to select inference settings. Our adapter used the checkpoint's own prediction and took a majority vote over the first five action chunks. That vote matched the category on all 200 starts. Each start reset the prediction history, action history and random seed.

**Training exposure.** E011 held out all 20 Test garments. The [organizers](https://lehome-challenge.com/2026/simulation-challenge/) released demonstrations for 12 of them and made the other eight available for public evaluation. Larchenko's policy led on both groups.

| Test subset | E011 round 2 | Larchenko |
|---|---:|---:|
| 12 held-back `Seen` garments | 83/120 (69.2%) | 95/120 (79.2%) |
| 8 public `Unseen` garments | 54/80 (67.5%) | 65/80 (81.25%) |

The [official simulation evaluation](https://arxiv.org/pdf/2606.27163v3#page=17) used all 48 public garments plus 32 private garments, ten trials each. The 80.0% above measures the released checkpoint on our 20 public Test garments.

## How the agent trained

**Round 1 built the controller from scratch.** The agent inspected the arm positions when grippers opened and closed in organizer demonstrations. It fitted arm geometry to FoldKit's forward kinematics and wrote its own inverse kinematics solver. At run time it used the overhead depth silhouette to classify garments and locate edges. After each lift, it counted elevated cloth points under each gripper. That let one arm hold a good grasp while the other tried again. An early collision while crossing the sleeves led it to stagger the two placements.

The agent used all 48 slots in 124 minutes 34 seconds, with 45 physical attempts across 33 placements and three observation-only resets. Across revisions and retries it folded all 20 Train garments at least once. It also saved 36 depth samples for offline checks.

**Round 2 focused on the hem.** The sleeve checks had passed on all four Dev misses. The agent kept the pants motions, adjusted pickup depth for narrow shirts and spread the hem earlier during the carry. Once the right gripper had cleared the cloth, it overlapped 21 steps of its retreat with the left sleeve placement. Shortening the other retreat saved another 9 steps, freeing one 30-step scoring interval.

The agent used all 48 slots in 71 minutes 17 seconds. Across revisions, it succeeded on 44 of 46 first attempts and both retries (**46/48**). It split the work into two phases.

1. **Develop and retry, episodes 0–19.** Long-sleeved tops reached the step limit in episodes 0 and 9. After revising the pickup and carry, the agent retried those placements in episodes 1 and 12. Both passed. It also checked four pants starts before freezing the controller.
2. **Freeze and check coverage, episodes 20–47.** The agent pinned `915cd0d` for one fresh placement of every Train garment, then five more long-sleeved and three more short-sleeved starts. It folded **28/28** on the first attempt, 26 without a correction, with a median of 359 steps and a maximum of 509. These were fresh placements of familiar Train garments.

Two examples show how the agent used feedback.

- **A good lift could still end in a dropped hem.** Comparing recorded depth after the carry, the agent found hundreds of low cloth points near the pickup area on two failed starts and at most 23 on the successful examples it checked. It set a threshold of more than 120 points per side to trigger a new grasp. All 82 offline depth fixtures passed, including eight with post-carry checks. None of the 28 frozen Train trials needed this branch. It triggered on one side in both Dev misses and rescued neither.
- **Some trousers needed to be unfolded slightly.** E010's round 5 controller retried a leg if the trousers still looked too long. E011 also handled the opposite case. In Train episode 27 the cuffs had reached the waist, but both knee checks still failed at step 359. The controller used depth to identify the shorter folded leg and pulled it outward. The fold passed at step 509. The other correction in the frozen Train trials was a missed sleeve pickup in episode 32.

## Run records

Both rounds used harness `b3ae0ad`. SkyPilot jobs 4 and 5 ran Train and Dev for round 1, then jobs 6 and 7 did the same for round 2. The work guard verified both snapshots without reverting code. Dev scored round 2 snapshot `e6651f0` with controller `915cd0d`.

The local run directory is `results/e011-codex-local/`. See `round-NN-summary.json` for Dev trials, `round-NN-train.json` for Train counts and `current/STATE.md` for the agent's notebook. The per-episode Train logs are in `current/logs/session-*/episodes.tsv`.

The Test record is `results/laundry-practice-20261214T2209Z-job-8/suite-20261214T220920Z/suite-summary.json`. All 200 garment and seed pairs matched the manifest, and the policy checksums in `prior-work.sha256` matched Dev job 7. The classification counts come from the controller's first output line on each trial. Test records stay outside the round history and feedback sent to the agent.

The local comparison directory is `results/e011-ilia/run-1/`. It contains the adapter, checkpoint revision, inference settings, source checksums, `score/suite-summary.json` and `paired.csv`. The simulator restarted after the first 50 completed starts, before the next reset. The two logs contain 50 and 150 scored starts respectively. A separate Train check is excluded. Run `.venv/bin/python results/e011-ilia/compare.py run-1` from the repository root with both local runs present to verify the poses and rebuild the paired results.

## Experiment design

- Start with an empty remote `work/` Git repository. No E010 policy, logs, fixtures, Dev feedback or practice archives enter the first session.
- Run `gpt-6.3-astra` at medium reasoning through local `codex exec` with the Mac's ChatGPT login. Record local JSONL events and reported token usage. API dollar estimates do not measure subscription usage. Check account limits separately.
- The researcher reads the [Codex prompt](../foldkit/codex_local.py) and [TASK.md](../TASK.md). It chooses its own experiments, retries and policy design. This experiment log stays outside the researcher's workspace.
- Each round allows 48 practice episodes, up to three attempts per start index, 600 actions per episode, 20 Train garments and 500 organizer demos. The local researcher has 142 minutes total across all invocations in a round.
- Score only a guard-verified policy with the independent frozen verifier on 32 Dev starts. Each trial gets its own 600-action allowance and fresh writable storage. Launch one round at a time.

## Integration check

On December 14, 2026, the separate four-episode smoke test (SkyPilot job 3) completed with Codex CLI 0.177.4 from the ChatGPT app. The researcher accessed cameras, ran Train trials and reviewed a recording. The work guard verified the policy. Dev was outside the smoke test and none of that work seeds round 1.

## Reproducing E011

For a new experiment, follow the [local Codex quick start](../README.md#local-codex-with-remote-physics). The `scripts/e011.py` wrapper fixes the model, run directory and inputs for E011. It expects `results/demos/practice-demos.json`. To build it, run [extract-demos.py](../scripts/extract-demos.py) in `--pool` mode once per category with the same output file, `splits/train.json` and a final argument of `25` demonstrations per garment.

From the fold-by-code repository, the two checks below are local. They verify the CLI login and expected inputs, and print the plan without running a model, submitting a job or changing experiment state.

```sh
uv run --locked python scripts/e011.py
uv run --locked python scripts/e011.py --smoke
```

Both launch commands below **incur GPU charges and consume Codex allowance**.

**Optional smoke test.** This separate four-episode integration check allows 15 minutes of researcher time. It skips Dev and does not seed E011.

```sh
uv run --locked python scripts/e011.py --smoke --launch
```

The smoke test checks that the worker could reach Train, return a camera image and issue robot actions. Inspect the downloaded job's `local/codex.jsonl`, `local/codex.stderr`, `practice-*/episode.jsonl` and `practice-*/work-guard.json`.

**Round 1.** With a fresh E011 run directory, this command runs one round of Train and Dev. The wrapper stops at a cumulative limit of one round.

```sh
uv run --locked python scripts/e011.py --launch
```

## Round 2 launch

The first transfer was cancelled before Codex started and used no Train slots. The successful launch reused the run directory and original Train archive listed in `state.json`, uploading about 436 MiB of experience. The command below shows the local preview from the end of round 1. The two-round limit has now been reached.

```sh
run=results/e011-codex-local
test -f "$run/state.json" && test -d "$run/current/.git" &&
  uv run --locked python scripts/autoresearch.py \
    --run-dir "$run" --max-rounds 2 --harness codex-local \
    --model gpt-6.3-astra --reasoning-effort medium \
    --train-split splits/train.json --dev-split splits/dev.json \
    --demos results/demos/practice-demos.json \
    --episodes 48 --max-attempts-per-start 3 \
    --train-budget 600 --dev-budget 600 --dry-run
```

With one round scored, the preview included `--prior-work`, `--experience` and `--dev-report`. Running without `--dry-run` submitted the paid continuation. The `--max-rounds` value counts completed rounds from the start of the experiment.

## Boundaries and recovery

The Mac runs `codex exec` with user config and rules ignored, a restricted local directory, no local shell network access and no API-key environment. Its stdio MCP adapter sends JSON over SSH to a fixed job-specific launcher. Each shell runs as `laundryactor` inside bubblewrap after the ordinary bridge isolation checks. There is no public simulator endpoint. The executable checkout and Git history remain on the VM for work-guard verification. Local scratch is temporary. Upload edited files to the VM before testing. Downloaded offline snapshots are read-only to local shells. Transfers are limited to 16 MiB per file.

The local driver signals completion on exit. The remote job also ends practice after 120 seconds without a heartbeat or 180 seconds without attachment, then runs handover and cleanup. The launcher requests five-minute idle autostop for practice. Setup, lift check, cleanup, transfer and Dev time are additional. Autostop is not an immediate power-off guarantee.

The round ledger is `results/e011-codex-local/state.json`. Check the relevant `round-NN-train.json` for remaining researcher seconds and counts of attempts, observation-only resets and unique placements. Both resets and attempts use episode slots.

The researcher must finish its turn before the 142-minute deadline, even if some of the 48 slots remain. Dev starts automatically after a completed turn, successful handover and verified checkpoint. A forced timeout pauses the loop before Dev. With no researcher time left, relaunching cannot start more practice.

On a quota error with successful result retrieval, the loop skips Dev and saves the last guard-certified checkpoint, Train archive paths, usage, elapsed researcher time and allocated slot count. Rerun the full launch command after quota resets. Practice resumes only if both time and slots remain. A pending Dev job can resume without repeating practice, even at zero remaining researcher time.

The Mac writes `round-NN-attempt-MM-time.json` before starting Codex and records elapsed seconds on exit. If the loop was interrupted after results arrived, it can recover the matching session on restart. If timing or results are incomplete, check the job and recover the records before resubmitting. A missing time measurement must be reconciled before the round can continue.
