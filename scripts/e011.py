"""E011. Default invocation validates the local setup and prints a plan only."""
import argparse
import json
from pathlib import Path
import subprocess
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foldkit import codex_local


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", action="store_true", help="submit paid GPU jobs and use local Codex allowance")
    parser.add_argument("--smoke", action="store_true", help="separate four-episode practice only, no Dev")
    args = parser.parse_args()
    codex_local.preflight()
    sky_python = Path.home() / ".local/share/uv/tools/skypilot/bin/python"
    if not sky_python.is_file():
        parser.error("missing SkyPilot environment")
    demos = ROOT / "results/demos/practice-demos.json"
    if not demos.is_file():
        parser.error("prepare results/demos/practice-demos.json first")
    examples = json.loads(demos.read_text())
    pool = json.loads((ROOT / "splits/train.json").read_text())["garments"]
    if sum(map(len, pool.values())) != 20 or any(
            len(examples[cat][name]) != 25 for cat, names in pool.items() for name in names):
        parser.error("expected 25 demonstrations for each of 20 Train garments")
    dev = json.loads((ROOT / "splits/dev.json").read_text())
    if dev["name"] != "dev" or len(dev["tasks"]) != 32:
        parser.error("expected the 32-start Dev suite")
    run = ROOT / "results/e011-codex-local"
    if (run / "current").exists() and not (run / "state.json").exists():
        parser.error("unexpected current/ without E011 state")
    if (run / "state.json").exists():
        state = json.loads((run / "state.json").read_text())
        if state.get("experiment") != "e011-codex-local":
            parser.error("refusing to inherit a different run")
    shared = ["--harness", "codex-local", "--model", "gpt-6.3-astra", "--train-split", "splits/train.json",
              "--demos", str(demos), "--reasoning-effort", "medium"]
    print("Local ChatGPT login verified. 20 Train garments, 500 demonstrations, 32 Dev starts.", flush=True)
    if args.smoke:
        cmd = [str(sky_python), "scripts/submit-practice.py", *shared, "--budget", "600",
               "--episodes", "4", "--local-smoke"]
        if not args.launch:
            print("[dry-run] Separate smoke session:", *cmd)
            return
    else:
        cmd = [sys.executable, "scripts/autoresearch.py", *shared, "--episodes", "48",
               "--train-budget", "600", "--dev-budget", "600",
               "--run-dir", str(run), "--dev-split", "splits/dev.json", "--max-rounds", "1"]
        if not args.launch:
            cmd.append("--dry-run")
    if args.launch and sys.platform == "darwin" and shutil.which("caffeinate"):
        cmd = ["caffeinate", "-i", *cmd]
    raise SystemExit(subprocess.call(cmd, cwd=ROOT))


if __name__ == "__main__":
    main()
