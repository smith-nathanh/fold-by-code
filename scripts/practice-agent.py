"""Run one bounded rho-agent session after the public observation is available."""
import asyncio
import json
import os
from pathlib import Path
import sys
import time

from laundry_robot import Robot
from rho_agent import Access, Agent, AgentConfig, SessionStore
from rho_agent.client.pricing import can_price, prices_from_env
from rho_agent.sandbox import create_sandbox
import subprocess

# scripts/run-practice.sh and sky/lehome-practice.yaml allow for MAX_WALL_MINUTES
# plus simulator start-up; raise their timeouts together with this one.
MAX_COST_USD = float(os.environ.get("LAUNDRY_MAX_COST", 8))
MAX_WALL_MINUTES = 150
MAX_TURNS = 500
MAX_CONSOLIDATION_TURNS = 25
CONSOLIDATION_MAX_COST_USD = 2.0
CONSOLIDATION_MAX_WALL_SECONDS = 15 * 60
# USD per million tokens: input, cached input, output. Used for OpenAI models
# absent from rho-agent's openai_prices.json (Anthropic models like
# claude-fable-5-2 are priced directly from rho-agent's anthropic_prices.json).
PRICES = {"gpt-6.2-sol": ("2", "0.1", "10"), "gpt-6.2-astra": ("8", "0.4", "40")}

PREFLIGHT = """
import glob, os, socket, sys
sys.path.insert(0, os.getcwd())
from laundry_robot import Robot
assert 'joints' in Robot().observe(), 'bridge gave no observation'
for path in sys.argv[1:]:
    assert not os.access(path, os.R_OK), path + ' is readable by the actor'
for entry in glob.glob('/proc/[0-9]*/cmdline'):
    if entry.split('/')[2] == str(os.getpid()):
        continue
    try:
        command = open(entry, 'rb').read()
    except OSError:
        continue
    assert b'sim-observer' not in command and b'laundry_robot.bridge' not in command, \\
        'the simulator or bridge process is visible to the actor'
probe = socket.socket()
probe.settimeout(3)
try:
    probe.connect(('169.254.169.254', 80))
except OSError:
    pass
else:
    raise AssertionError('the cloud metadata service is reachable by the actor')
"""


async def main():
    workspace = Path.cwd()
    store = workspace.parent / "sessions"
    store.mkdir(mode=0o700)
    model = os.environ.get("LAUNDRY_MODEL", "gpt-6.2-sol")
    is_anthropic = model.startswith("claude-")
    base_url = "https://api.anthropic.com" if is_anthropic else "https://api.openai.com/v1"
    if model in PRICES:
        price = PRICES[model]
        os.environ.update(RHO_AGENT_PRICE_INPUT=price[0], RHO_AGENT_PRICE_CACHED_INPUT=price[1],
                          RHO_AGENT_PRICE_OUTPUT=price[2])
    if not can_price(model, prices_from_env()):
        raise RuntimeError(f"Missing model price for cost accounting: {model}")
    access = Access(deny_read=Access().deny_read + (str(store),))
    sandbox = create_sandbox(access, workspace)
    # Before any inference, check from inside the actor's own OS sandbox that the
    # public bridge works and that the evaluator's side is out of reach.
    preflight = workspace.parent / "preflight.py"
    preflight.write_text(PREFLIGHT)
    try:
        subprocess.run(sandbox.wrap([sys.executable, str(preflight), *sys.argv[1:]]),
                       cwd=workspace, env=sandbox.env(), check=True)
    finally:
        preflight.unlink()
    reasoning_effort = os.environ.get("LAUNDRY_REASONING_EFFORT", "medium")
    if reasoning_effort not in ("low", "medium", "high"):
        raise RuntimeError(f"Unsupported reasoning effort: {reasoning_effort}")
    eval_agent = os.environ.get("LAUNDRY_EVAL_AGENT") == "1"
    will_consolidate = not eval_agent and os.environ.get("LAUNDRY_CONSOLIDATE", "1") != "0"
    consolidate_reserve = CONSOLIDATION_MAX_COST_USD if (will_consolidate and MAX_COST_USD > CONSOLIDATION_MAX_COST_USD + 1.0) else 0.0
    actor_max_cost = round(MAX_COST_USD - consolidate_reserve, 2)
    deadline = time.time() + MAX_WALL_MINUTES * 60
    actor_wall_seconds = (MAX_WALL_MINUTES - 15) * 60 if will_consolidate else MAX_WALL_MINUTES * 60
    actor_deadline = time.time() + actor_wall_seconds
    config = AgentConfig(model=model, base_url=base_url,
                         system_prompt="You are controlling a simulated two-arm robot. Work from the terminal and inspect camera images with view_image.",
                         working_dir=str(workspace), access=access,
                         tools=["bash", "view_image"], reasoning_effort=reasoning_effort,
                         max_cost_usd=actor_max_cost, max_wall_seconds=actor_wall_seconds,
                         max_call_seconds=120, compact_at_tokens=240_000)
    api_key = sys.stdin.readline().strip()
    if not api_key:
        raise RuntimeError("Model API credential missing")

    def create_session(cfg):
        os.environ["RHO_AGENT_API_KEY"] = api_key
        try:
            return SessionStore(store).create_session(Agent(cfg))
        finally:
            os.environ.pop("RHO_AGENT_API_KEY", None)

    try:
        session = create_session(config)
        # The caps stop the run without warning, so the actor is told what they are.
        (workspace / "session.json").write_text(json.dumps(dict(
            deadline_unix=actor_deadline, max_model_calls=MAX_TURNS,
            max_cost_usd=actor_max_cost)))
        carried_files = [p for p in (workspace / "work").iterdir()
                         if p.name not in (".git", ".gitignore")]
        has_dev_report = (workspace / "DEV_REPORT.md").exists()
        dev_note = (
            "DEV_REPORT.md summarizes the latest zero-shot validation pass rates across ALL FOUR "
            "garment categories (`pant_short`, `pant_long`, `top_short`, `top_long`) and notes from "
            "recent discarded rounds; read it before you act. Immediately after this session, an "
            "automated zero-shot verifier will run `python -m work.fold` (1 episode per trial, "
            "600-step budget, NO category label, NO resets) across unseen garments from all four "
            "categories, and will keep your library only if overall validation score improves "
            "without regressing already-working categories. So `python -m work.fold` MUST "
            "auto-classify the garment from the overhead camera/depth and fold all four categories "
            "cleanly. "
            if has_dev_report else ""
        )
        if eval_agent:
            prompt = (
                "Read TASK.md. This is a single-episode held-out evaluation trial (no resets; "
                "call r.spec() for the action budget). "
                "work/ holds the frozen folding library: read work/README.md, run its main "
                "autonomous entrypoint (e.g. `python -m work.fold`) first, and inspect the result. "
                "Only intervene manually using the library's primitives if it fails or leaves an "
                "incomplete fold with steps remaining. Put any diagnostic photos in scratch/. "
                f"You have at most {MAX_WALL_MINUTES} minutes, {MAX_TURNS} model calls and "
                f"${MAX_COST_USD} of model spend."
            )
        else:
            carried = ("work/ holds the library earlier sessions saved (with git history); "
                       "read work/README.md and `git -C work log --oneline -n 10` before you act, "
                       "identify where the current library falls short (step count, first-try reliability, "
                       "autonomy without manual pixel picks, or new starts/garments), and refactor, "
                       "speed up, or extend it cleanly. "
                       if carried_files else "")
            starts_mode = os.environ.get("LAUNDRY_STARTS", "same")
            if starts_mode == "practice_pool":
                goal = (
                    "Read TASK.md. This is an open multi-garment practice session across ALL FOUR "
                    "garment categories (`pant_short`, `pant_long`, `top_short`, `top_long`) with "
                    "varied random poses. Call r.spec() to see available categories (`practice_pool`), "
                    "episodes, and retry limits. You choose what to practice: call "
                    "`r.reset(category='pant_long')` (or `'pant_short'`, `'top_short'`, `'top_long'`, "
                    "with optional `garment_index=0..4`) to switch garments in place (~5 s) with a "
                    "fresh random pose, `r.reset()` for another garment/pose in the current category, "
                    "or `r.reset(same_start=True)` to debug a failed start. During practice, "
                    "`obs['practice_category']` tells you which category is on the table, but your "
                    "autonomous entrypoint `work/fold.py` (invoked with no CLI arguments as "
                    "`python -m work.fold`, connecting via `Robot()`) MUST NEVER rely on "
                    "`practice_category` — it will be graded blind across all four categories without "
                    "that key! Make sure `work/__init__.py` and `work/fold.py` exist and run cleanly "
                    "via `python -m work.fold`. "
                    "Work systematically until `python -m work.fold` reliably classifies and folds all "
                    "four categories across varied poses well under 600 steps, pacing yourself by "
                    "`obs['episodes_left']` (save the last few episodes to verify `python -m work.fold` "
                    "across all four categories, and commit clean milestones to work/ as you go). Save "
                    "lightweight fixtures for every category in work/fixtures/ and run offline regression "
                    "tests before finishing. You may stop early once all four categories are solid and verified. "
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
                "Put debug photos, raw dumps and throwaway probes in scratch/ (not carried over); "
                "keep only reusable code, docs, tests and lightweight observation fixtures in work/ "
                "and commit milestones in work/. "
                f"You have at most {int(actor_wall_seconds // 60)} minutes, {MAX_TURNS} model calls and "
                f"${actor_max_cost:.2f} of model spend. The session stops without warning at whichever "
                "comes first, so save anything worth keeping to work/ as you go."
            )
        result = await session.run(prompt, max_turns=MAX_TURNS)
        (workspace.parent / "agent-result.json").write_text(json.dumps(
            dict(status=result.status, usage=result.usage, text=result.text), indent=2))
        print("Actor ended:", result.status, "usage:", result.usage, flush=True)

        # Post-episode consolidation: run a short CPU-only wrap-up turn to tidy
        # work/, update documentation, verify offline tests, and commit to git.
        spent = float((result.usage or {}).get("total_cost_usd", 0.0))
        remaining_cost = MAX_COST_USD - spent
        remaining_wall = deadline - time.time()
        if (will_consolidate and remaining_cost >= 0.25 and remaining_wall >= 180):
            consolidate_cfg = AgentConfig(
                model=model, base_url=base_url,
                system_prompt="You are curating the persistent robot folding library in work/ for the next session. Do not call the robot simulator.",
                working_dir=str(workspace), access=access,
                tools=["bash"], reasoning_effort=reasoning_effort,
                max_cost_usd=min(CONSOLIDATION_MAX_COST_USD, remaining_cost),
                max_wall_seconds=min(CONSOLIDATION_MAX_WALL_SECONDS, remaining_wall),
                max_call_seconds=120, compact_at_tokens=240_000)
            consolidator = create_session(consolidate_cfg)
            summary = (result.text or "").strip()
            if len(summary) > 4000:
                summary = summary[:4000] + "\n...[truncated]"
            c_result = await consolidator.run(
                "The robot episodes are over. Do NOT contact the robot bridge.\n"
                "Review work/ (`git -C work status`, `git -C work diff`, and files in work/ and scratch/) "
                "and leave work/ clean and ready for the next agent:\n"
                "1. Remove throwaway one-off scripts, raw debug PNGs, and hardcoded joint recordings "
                "from work/ (keep reusable modules, offline tests, and lightweight observation fixtures).\n"
                "2. Ensure work/README.md clearly documents the library layout, how to run it, what was "
                "actually verified on which starts, and one-sentence notes on dead ends.\n"
                "3. Run any offline unit/geometry/perception tests in work/ and verify `python -m work.fold` "
                "imports cleanly; if an uncommitted half-finished edit breaks tests, either fix it cleanly "
                "or revert it back to the last clean milestone commit.\n"
                "4. Commit the final state in work/ with `git -C work add -A && git -C work commit -m ...`.\n\n"
                f"Actor session status: {result.status}\nActor final summary:\n{summary or '(none)'}",
                max_turns=MAX_CONSOLIDATION_TURNS)
            (workspace.parent / "consolidation-result.json").write_text(json.dumps(
                dict(status=c_result.status, usage=c_result.usage, text=c_result.text), indent=2))
            print("Consolidator ended:", c_result.status, "usage:", c_result.usage, flush=True)
    finally:
        api_key = ""


if __name__ == "__main__":
    asyncio.run(main())
