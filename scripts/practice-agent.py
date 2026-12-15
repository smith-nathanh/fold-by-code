"""Run one bounded coding-agent session (rho-agent, claude-code, codex, gemini-cli, or custom)."""
import asyncio
import json
import os
from pathlib import Path
import sys
import time

from foldkit.client import Robot
from foldkit.finalize import finalize
from foldkit.harnesses import (
    SUPPORTED_HARNESSES,
    _wrap_bwrap,
    default_model_for_harness,
    fatal_provider_error,
    run_harness,
    run_preflight,
    validate_harness_runtime,
)

# scripts/run-practice.sh and sky/lehome-practice.yaml allow for MAX_WALL_MINUTES
# plus simulator start-up; raise their timeouts together with this one.
MAX_COST_USD = float(os.environ.get("LAUNDRY_MAX_COST", 8))
MAX_WALL_MINUTES = 150
MAX_TURNS = 500
MAX_CONSOLIDATION_TURNS = 25
CONSOLIDATION_MAX_COST_USD = 2.0
CONSOLIDATION_MAX_WALL_SECONDS = 15 * 60


async def main():
    workspace = Path.cwd()
    store = workspace.parent / "sessions"
    store.mkdir(mode=0o700)
    harness = os.environ.get("LAUNDRY_HARNESS", "rho-agent")
    if harness not in SUPPORTED_HARNESSES:
        raise RuntimeError(f"Unsupported harness: {harness}")
    custom_cmd = os.environ.get("LAUNDRY_HARNESS_CMD", "")
    model = os.environ.get("LAUNDRY_MODEL") or default_model_for_harness(harness)
    reasoning_effort = os.environ.get("LAUNDRY_REASONING_EFFORT", "medium")
    if reasoning_effort not in ("low", "medium", "high"):
        raise RuntimeError(f"Unsupported reasoning effort: {reasoning_effort}")

    # Fail fast on missing CLI binaries, pricing, or mismatched harness/model
    # before waiting for Isaac Sim to boot in run_preflight().
    validate_harness_runtime(harness, model, custom_cmd=custom_cmd)

    # Before any inference, check from inside the actor's own OS sandbox that the
    # public bridge works and that the evaluator's side is out of reach.
    run_preflight(workspace, sys.argv[1:], harness=harness, store_dir=store)

    eval_agent = os.environ.get("LAUNDRY_EVAL_AGENT") == "1"
    will_consolidate = not eval_agent and os.environ.get("LAUNDRY_CONSOLIDATE", "0") == "1"
    consolidate_reserve = (
        CONSOLIDATION_MAX_COST_USD
        if (will_consolidate and MAX_COST_USD > CONSOLIDATION_MAX_COST_USD + 1.0)
        else 0.0
    )
    actor_max_cost = round(MAX_COST_USD - consolidate_reserve, 2)
    deadline = time.time() + MAX_WALL_MINUTES * 60
    # Leave time inside the job's own limit for what follows the actor: the
    # scripted hand-over (up to ~6 minutes of checks) or the consolidation turn.
    actor_wall_seconds = (MAX_WALL_MINUTES - (15 if will_consolidate else 8)) * 60

    api_key = sys.stdin.readline().strip()
    if not api_key:
        raise RuntimeError("Model API credential missing")

    try:
        carried_files = [p for p in (workspace / "work").iterdir()
                         if p.name not in (".git", ".gitignore")]
        has_dev_report = (workspace / "DEV_REPORT.md").exists()
        dev_note = (
            "DEV_REPORT.md gives, when there were earlier sessions, the zero-shot validation score of each across ALL "
            "FOUR garment categories (`pant_short`, `pant_long`, `top_short`, `top_long`), and the "
            "work/ commit each score belongs to; read it before you act. Immediately after this session, an "
            "automated zero-shot verifier will run `python -m work.fold` (1 episode per trial, "
            "600-step budget, NO category label, NO resets) across unseen garments from all four "
            "categories. The next session receives your library together with that score and "
            "every earlier one. So `python -m work.fold` MUST "
            "auto-classify the garment from the overhead camera/depth and fold all four categories "
            "cleanly. "
            if has_dev_report else ""
        )
        if eval_agent:
            prompt = (
                "Read TASK.md. This is a single-episode held-out evaluation trial (no resets; "
                "call r.spec() for the action budget). "
                "work/ holds the frozen folding library: read work/STATE.md (if present) and "
                "work/README.md, run its main autonomous entrypoint (e.g. `python -m work.fold`) "
                "first, and inspect the result. Only intervene manually using the library's "
                "primitives if it fails or leaves an incomplete fold with steps remaining. Put "
                "any diagnostic photos in scratch/. "
                f"Session budgets are {int(actor_wall_seconds // 60)} minutes, {MAX_TURNS} model calls and "
                f"${actor_max_cost:.2f} of model spend."
            )
        else:
            carried = (
                "work/ holds the library earlier sessions saved (with git history); "
                "read work/STATE.md (if present), work/README.md, and `git -C work log --oneline -n 10` "
                "before you act so you do not repeat dead ends, identify where the current library "
                "falls short (step count, first-try reliability, autonomy without manual pixel picks, "
                "or new starts/garments), and refactor, speed up, or extend it cleanly. "
                if carried_files else ""
            )
            starts_mode = os.environ.get("LAUNDRY_STARTS", "same")
            if starts_mode == "practice_pool":
                # The session may offer one category only (autoresearch --only).
                every = ["pant_short", "pant_long", "top_short", "top_long"]
                try:
                    offered = [c for c in every if c in Robot().spec().get("practice_pool", {})] or every
                except Exception:
                    offered = every
                names = ", ".join(f"`{c}`" for c in offered)
                if len(offered) == 1:
                    scope = (
                        f"This is a practice session on one garment category, {names}, with varied random "
                        "poses. Work on that category: `r.reset()` gives another garment and pose, "
                        "`r.reset(garment_index=0..4)` picks a garment, and `r.reset(same_start=True)` "
                        "retries a failed start. The other categories are not offered here but are still "
                        "validated afterwards, so keep their code paths and the garment classifier working. "
                    )
                    finish = (
                        f"Work systematically until `python -m work.fold` reliably folds {names} across "
                        "varied poses well under 600 steps, without breaking the other categories, "
                    )
                else:
                    scope = (
                        f"This is an open multi-garment practice session across the garment categories "
                        f"{names} with varied random poses. You choose what to practice: call "
                        "`r.reset(category='pant_long')` (or another category, with optional "
                        "`garment_index=0..4`) to switch garments in place (~5 s) with a fresh random "
                        "pose, `r.reset()` for another garment/pose in the current category, or "
                        "`r.reset(same_start=True)` to debug a failed start. "
                    )
                    finish = (
                        "Work systematically until `python -m work.fold` reliably classifies and folds all "
                        "four categories across varied poses well under 600 steps, "
                    )
                goal = (
                    "Read TASK.md. " + scope +
                    "Call r.spec() to see available categories (`practice_pool`), demonstrations "
                    "(`demos`, when provided), `train_variation`, episodes, and retry limits. Run whole attempts with "
                    "`r.trial(...)`; review=True lets you inspect any recorded Train step before resetting. "
                    "r.dataset() gives persistent Train sensor, motion and score histories across rounds. "
                    "`foldkit.variants` can stress-test recognition offline on recorded Train clouds. "
                    "Keep synthetic checks separate from physical fold results. "
                    "See TASK.md for offline evaluation, physical coverage and historical regression runs. "
                    "r.compare(...) runs two work/ commits on matching starts of the Train garments you choose "
                    "and the candidate on fresh positions. Use r.coverage('HEAD') or r.coverage(baseline, candidate) "
                    "to see which garments and placements each revision ran on (see TASK.md). During practice, "
                    "`obs['practice_category']` tells you which category is on the table, but your "
                    "autonomous entrypoint `work/fold.py` (invoked with no CLI arguments as "
                    "`python -m work.fold`, connecting via `Robot()`) MUST NEVER rely on "
                    "`practice_category` — it will be graded blind across all four categories without "
                    "that key! Make sure `work/__init__.py` and `work/fold.py` exist and run cleanly "
                    "via `python -m work.fold`. " + finish +
                    "committing clean milestones to work/ "
                    "as you go. Save lightweight fixtures for every category you practice in "
                    "work/fixtures/ and run offline regression tests before finishing. You may stop "
                    "early once what this session offers is solid and verified. "
                )
            elif starts_mode == "varied":
                goal = (
                    "Read TASK.md. This is a multi-start practice session: your goal is to fold as "
                    "many distinct starts as you can using reusable camera-driven code in work/, not "
                    "just fold once and stop. Call r.spec() to see how many starts, episodes, and "
                    "retries per start you have. Use r.reset(same_start=True) when debugging a failed "
                    "attempt on the same start, and r.reset() to advance to the next start (a fold "
                    "always advances). "
                )
            else:
                goal = (
                    "Read TASK.md and fold the garment. This is a practice session with several "
                    "episodes from the same start; r.spec() says how many. "
                )
            prompt = (
                goal + carried + dev_note +
                "Maintain work/STATE.md with your verified results, open failure modes, failed lessons "
                "/ dead ends (so later rounds never retry them), and next hypotheses. "
                "CRITICAL: Once `episodes_left == 0`, do NOT make untested guesses or edits to control "
                "code (`work/*.py`) — if your last episode broke something, `git checkout` or `git revert` "
                "to an earlier simulator-tested commit instead; the harness automatically reverts any "
                "untested post-episode edits to control `.py` files. "
                "Put debug photos, raw dumps and throwaway probes in scratch/ (not carried over); "
                "keep only reusable code, docs, tests and lightweight observation fixtures in work/ "
                "and commit milestones in work/. "
                f"Session budgets are {int(actor_wall_seconds // 60)} minutes, {MAX_TURNS} model calls and "
                f"${actor_max_cost:.2f} of model spend. Each trial prints a remaining budget line. Call "
                "r.budget() any time for remaining time, new episodes, model calls and estimated dollars. "
                "Unknown means this harness does not report that counter live."
            )

        img_hint = "view_image" if harness == "rho-agent" else "your image-viewing tool"
        result = await run_harness(
            harness,
            prompt=prompt,
            system_prompt=f"You are controlling a simulated two-arm robot. Work from the terminal and inspect camera images with {img_hint}.",
            workspace=workspace,
            store_dir=store,
            model=model,
            api_key=api_key,
            reasoning_effort=reasoning_effort,
            max_cost_usd=actor_max_cost,
            max_wall_seconds=actor_wall_seconds,
            max_turns=MAX_TURNS,
            allow_view_image=True,
            custom_cmd=custom_cmd,
            session_phase="evaluation" if eval_agent else "practice",
        )
        # A billing or credential failure ends the round: nothing after it can
        # reach the model, and the work it leaves is cut off mid-experiment.
        fatal = fatal_provider_error(result.status, result.text) if result.status.startswith("error") else None
        record = dict(harness=harness, status=result.status, usage=result.usage, text=result.text)
        if fatal:
            record["fatal_error"] = fatal
        (workspace.parent / "agent-result.json").write_text(json.dumps(record, indent=2))
        print("Actor ended:", result.status, "usage:", result.usage, flush=True)
        if fatal:
            print("Actor hit a fatal provider error; skipping consolidation:", fatal, flush=True)

        # Scripted hand-over, at no model cost and whatever state the actor ended
        # in: the bridge's own episode log, scratch text logs, offline checks and
        # a commit of work/. The optional LLM consolidation below is off by default.
        if not eval_agent:
            try:
                episodes = Robot().history()
            except Exception as exc:  # bridge already gone: keep the rest of the hand-over
                print("Episode history unavailable:", repr(exc), flush=True)
                episodes = None
            try:
                report = finalize(workspace, episodes, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()),
                                  wrap=lambda cmd: _wrap_bwrap(cmd, workspace))
                (workspace.parent / "finalize-result.json").write_text(json.dumps(report, indent=2))
                print("Finalize:", json.dumps({k: v for k, v in report.items() if k != "checks"}),
                      "checks:", [(c["cmd"], c["returncode"]) for c in report["checks"]], flush=True)
            except Exception as exc:  # the session's result and spend must still be reported
                print("Finalize failed:", repr(exc), flush=True)

        # Fail fast if a third-party CLI errored immediately at startup/auth before
        # doing any work, so autoresearch does not waste a full Dev eval.
        total_tokens = (
            int((result.usage or {}).get("total_input_tokens", 0) or 0)
            + int((result.usage or {}).get("total_output_tokens", 0) or 0)
        )
        if result.status.startswith("error") and total_tokens == 0 and int((result.usage or {}).get("num_turns", 0) or 0) == 0:
            raise SystemExit(f"Actor harness failed before executing any turns: {result.status}: {result.text[:400]}")

        # Post-episode consolidation: run a short CPU-only wrap-up turn to tidy
        # work/, update STATE.md/README.md, verify offline tests, and commit to git.
        spent = float((result.usage or {}).get("total_cost_usd", 0.0))
        remaining_cost = MAX_COST_USD - spent
        remaining_wall = deadline - time.time()
        if will_consolidate and not fatal and remaining_cost >= 0.25 and remaining_wall >= 180:
            summary = (result.text or "").strip()
            if len(summary) > 4000:
                summary = summary[:4000] + "\n...[truncated]"
            c_result = await run_harness(
                harness,
                prompt=(
                    "The robot episodes are over. Do NOT contact the robot bridge.\n"
                    "Review work/ (`git -C work status`, `git -C work diff`, and files in work/ and scratch/) "
                    "and leave work/ clean and ready for the next agent:\n"
                    "1. Remove throwaway non-Python junk (raw debug PNGs, logs, hardcoded `.npy` dumps) "
                    "from work/ (keep reusable modules, offline tests, and lightweight observation fixtures; "
                    "do NOT delete or edit `.py` control modules that existed during simulator runs).\n"
                    "2. Do NOT introduce untested edits to control `.py` files (the harness enforces that "
                    "control code at HEAD matches a simulator-tested snapshot from this session). If an "
                    "uncommitted or post-episode edit was never tested on the simulator, revert it to the "
                    "last simulator-tested commit.\n"
                    "3. Update work/STATE.md (preserving prior failed lessons / dead ends and adding this "
                    "session's verified results, failure modes, dead ends, and next hypotheses) and keep "
                    "work/README.md concise and accurate.\n"
                    "4. Run any offline unit/geometry/perception tests in work/ and verify `python -m work.fold` "
                    "imports cleanly.\n"
                    "5. Commit the final state in work/ with `git -C work add -A && git -C work commit -m ...`.\n\n"
                    f"Actor session status: {result.status}\nActor final summary:\n{summary or '(none)'}"
                ),
                system_prompt="You are curating the persistent robot folding library in work/ for the next session. Do not call the robot simulator.",
                workspace=workspace,
                store_dir=store,
                model=model,
                api_key=api_key,
                reasoning_effort=reasoning_effort,
                max_cost_usd=min(CONSOLIDATION_MAX_COST_USD, remaining_cost),
                max_wall_seconds=min(CONSOLIDATION_MAX_WALL_SECONDS, remaining_wall),
                max_turns=MAX_CONSOLIDATION_TURNS,
                allow_view_image=False,
                custom_cmd=custom_cmd,
                session_phase="consolidation",
            )
            (workspace.parent / "consolidation-result.json").write_text(json.dumps(
                dict(harness=harness, status=c_result.status, usage=c_result.usage, text=c_result.text), indent=2))
            print("Consolidator ended:", c_result.status, "usage:", c_result.usage, flush=True)
    finally:
        api_key = ""


if __name__ == "__main__":
    asyncio.run(main())
