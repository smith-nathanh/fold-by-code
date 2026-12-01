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
# USD per million tokens: input, cached input, output. The pinned rho-agent has
# no table entry for these models. Sol's are from LiteLLM's list; Astra's are
# from third-party price lists. Both double above 272K input tokens, which
# compact_at_tokens below keeps the session under.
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
    price = PRICES[model]
    os.environ.update(RHO_AGENT_PRICE_INPUT=price[0], RHO_AGENT_PRICE_CACHED_INPUT=price[1],
                      RHO_AGENT_PRICE_OUTPUT=price[2])
    if not can_price(model, prices_from_env()):
        raise RuntimeError("Missing model price for cost accounting")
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
    config = AgentConfig(model=model, base_url="https://api.openai.com/v1",
                         system_prompt="You are controlling a simulated two-arm robot. Work from the terminal and inspect camera images with view_image.",
                         working_dir=str(workspace), access=access,
                         tools=["bash", "view_image"], reasoning_effort="medium",
                         max_cost_usd=MAX_COST_USD, max_wall_seconds=MAX_WALL_MINUTES * 60,
                         max_call_seconds=120, compact_at_tokens=240_000)
    os.environ["RHO_AGENT_API_KEY"] = sys.stdin.readline().strip()
    if not os.environ["RHO_AGENT_API_KEY"]:
        raise RuntimeError("OpenAI credential missing")
    try:
        session = SessionStore(store).create_session(Agent(config))
    finally:
        os.environ.pop("RHO_AGENT_API_KEY", None)
    # The caps stop the run without warning, so the actor is told what they are.
    (workspace / "session.json").write_text(json.dumps(dict(
        deadline_unix=time.time() + MAX_WALL_MINUTES * 60, max_model_calls=MAX_TURNS,
        max_cost_usd=MAX_COST_USD)))
    carried = ("work/ holds the library earlier sessions saved; read it before you act. "
               if any((workspace / "work").iterdir()) else "")
    starts = ("each with the garment laid out somewhere else" if os.environ.get("LAUNDRY_STARTS") == "varied"
              else "from the same start")
    result = await session.run(
        "Read TASK.md and fold the garment. This is a practice session with several "
        f"episodes, {starts}; r.spec() says how many. " + carried +
        f"You have at most {MAX_WALL_MINUTES} minutes, {MAX_TURNS} model calls and "
        f"${MAX_COST_USD} of model spend. The session stops without warning at whichever "
        "comes first, so save anything worth keeping to work/ as you go.",
        max_turns=MAX_TURNS)
    (workspace.parent / "agent-result.json").write_text(json.dumps(
        dict(status=result.status, usage=result.usage, text=result.text), indent=2))
    print("Actor ended:", result.status, "usage:", result.usage, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
