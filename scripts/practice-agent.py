"""Run one bounded rho-agent session after the public observation is available."""
import asyncio
import json
import os
from pathlib import Path
import sys

from laundry_robot import Robot
from rho_agent import Access, Agent, AgentConfig, SessionStore
from rho_agent.client.pricing import can_price
from rho_agent.sandbox import create_sandbox
import subprocess


async def main():
    workspace = Path.cwd()
    store = workspace.parent / "sessions"
    store.mkdir(mode=0o700)
    model = "gpt-6.1-sol"
    if not can_price(model):
        raise RuntimeError("Missing model price for cost accounting")
    access = Access(deny_read=Access().deny_read + (str(store),))
    sandbox = create_sandbox(access, workspace)
    # Exercise the actor's actual OS sandbox and the public bridge before inference.
    subprocess.run(sandbox.wrap([sys.executable, "-c",
                   "from laundry_robot import Robot; assert 'joints' in Robot().observe()"]),
                   cwd=workspace, env=sandbox.env(), check=True)
    config = AgentConfig(model=model, base_url="https://api.openai.com/v1",
                         system_prompt="You are controlling a simulated two-arm robot. Work from the terminal and inspect camera images with view_image.",
                         working_dir=str(workspace), access=access,
                         tools=["bash", "view_image"], reasoning_effort="medium",
                         max_cost_usd=4, max_wall_seconds=1200, max_call_seconds=120)
    os.environ["RHO_AGENT_API_KEY"] = sys.stdin.readline().strip()
    if not os.environ["RHO_AGENT_API_KEY"]:
        raise RuntimeError("OpenAI credential missing")
    try:
        session = SessionStore(store).create_session(Agent(config))
    finally:
        os.environ.pop("RHO_AGENT_API_KEY", None)
    result = await session.run("Read ACTOR.md and fold the garment. This is your first practice trial.",
                               max_turns=65)
    (workspace.parent / "agent-result.json").write_text(json.dumps(
        dict(status=result.status, usage=result.usage, text=result.text), indent=2))
    print("Actor ended:", result.status, "usage:", result.usage, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
