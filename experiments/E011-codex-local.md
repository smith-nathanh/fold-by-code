# E011 — Codex on the Mac, simulation on SkyPilot

Can a ChatGPT-authenticated Codex researcher develop a folding library from an empty repository using persistent Train experience? E010 round 5 scored 25/32 on Dev. E011 changes both researcher and harness, so their individual effects cannot be isolated.

## Plan

- Start with an empty remote `work/` Git repository. No E010 policy, logs, fixtures, Dev feedback or practice archives enter the first session.
- Run `gpt-6.3-astra` at medium reasoning through local `codex exec` with the Mac's ChatGPT login. Record local JSONL events and reported token usage. API dollar estimates do not measure subscription usage. Check account limits separately.
- The researcher reads the [Codex prompt](../foldkit/codex_local.py) and [TASK.md](../TASK.md). It chooses its own experiments, retries and policy design. This experiment log stays outside the researcher's workspace.
- Allow one round of 48 practice episodes, up to three attempts per start index, 600 actions per episode, 20 Train garments and 500 organizer demos. The local researcher has 142 minutes total across all invocations in this round.
- Score only a guard-verified policy with the independent frozen verifier on 32 Dev starts. Each trial gets its own 600-action allowance and fresh writable storage. Test stays sealed. Further rounds require an explicit new launch plan.

## Integration check

On December 14, 2026, the separate four-episode smoke test (SkyPilot job 3) completed with Codex CLI 0.177.4 from the ChatGPT app. The researcher accessed cameras, ran Train trials and reviewed a recording. The work guard verified the policy. Dev was outside the smoke test and none of that work seeds round 1.

## Operator commands

Follow the [local Codex setup](../README.md#local-codex-with-remote-physics) first. E011 also expects `results/demos/practice-demos.json`. To build it, run [extract-demos.py](../scripts/extract-demos.py) in `--pool` mode once per category with the same output file, `splits/train.json` and a final argument of `25` demonstrations per garment.

From the fold-by-code repository, the two checks below are local. They verify the CLI login and expected inputs, and print the plan without running a model, submitting a job or changing experiment state.

```sh
# Use the CLI from the successful Mac smoke test when an older Homebrew version is first on PATH.
export PATH="/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS:$PATH"
codex --version
uv run --locked python scripts/e011.py
uv run --locked python scripts/e011.py --smoke
```

The following commands **incur GPU charges and consume Codex allowance**. Use only when ready. First run the separate four-episode integration check, capped at 15 minutes of researcher time. It skips Dev and does not seed E011.

```sh
uv run --locked python scripts/e011.py --smoke --launch
```

Confirm that the worker could reach Train, return a camera image and run a trial. Inspect the downloaded job's `local/codex.jsonl`, `local/codex.stderr`, `practice-*/episode.jsonl` and `practice-*/work-guard.json`. Then start the full experiment when authorized.

```sh
uv run --locked python scripts/e011.py --launch
```

The Mac must stay connected with the lid open. The launcher uses `caffeinate -i` on macOS to inhibit idle sleep. It expects the project's existing SkyPilot environment, noninteractive SSH alias `laundry-practice`, rsync, and a current Codex CLI signed in with ChatGPT. As with other experiments the remote job uses committed sources from `git archive HEAD`.

## Boundaries and recovery

The Mac runs `codex exec` with user config and rules ignored, a restricted local directory, no local shell network access and no API-key environment. Its stdio MCP adapter sends JSON over SSH to a fixed job-specific launcher. Each shell runs as `laundryactor` inside bubblewrap after the ordinary bridge isolation checks. There is no public simulator endpoint. The executable checkout and Git history remain on the VM for work-guard verification. Local scratch is temporary. Upload edited files to the VM before testing. Downloaded offline snapshots are read-only to local shells. Transfers are limited to 16 MiB per file.

The local driver signals completion on exit. The remote job also ends practice after 120 seconds without a heartbeat or 180 seconds without attachment, then runs handover and cleanup. The launcher requests five-minute idle autostop for practice. Setup, lift check, cleanup, transfer and Dev time are additional. Autostop is not an immediate power-off guarantee.

The round ledger is `results/e011-codex-local/state.json`. Check `round-01-train.json` for remaining researcher seconds and counts of attempts, observation-only resets and unique placements. Both resets and attempts use episode slots.

The researcher must finish its turn before the 142-minute deadline, even if some of the 48 slots remain. Dev starts automatically after a completed turn, successful handover and verified checkpoint. A forced timeout pauses the loop before Dev. With no researcher time left, relaunching cannot start more practice.

On a quota error with successful result retrieval, the loop skips Dev and saves the last guard-certified checkpoint, Train archive paths, usage, elapsed researcher time and allocated slot count. Rerun the full launch command after quota resets. Practice resumes only if both time and slots remain. A pending Dev job can resume without repeating practice, even at zero remaining researcher time.

The Mac writes `round-01-attempt-NN-time.json` before starting Codex and records elapsed seconds on exit. If the loop was interrupted after results arrived, it can recover the matching session on restart. If timing or results are incomplete, check the job and recover the records before resubmitting. A missing time measurement must be reconciled before the round can continue.
