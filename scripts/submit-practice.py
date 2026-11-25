"""Submit the first agent job from the Mac after a live lift check passes."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

from dotenv import dotenv_values


def archive(repo, dest, args):
    subprocess.run(["git", "-C", str(repo), "archive", "-o", str(dest), *args], check=True)


def main():
    check = json.loads(Path(sys.argv[1]).read_text())
    for arm in ("left", "right"):
        import math
        if not math.dist(check[arm], [0, 0, 10]) <= 3:
            raise ValueError(f"Unverified lift for {arm}")
    repo = Path(__file__).resolve().parents[1]
    rho = Path.home() / "proj/rho-agent"
    key = dotenv_values(rho / ".env", interpolate=False)["OPENAI_API_KEY"]
    if not key:
        raise RuntimeError("OpenAI credential missing")
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "stage"
        stage.mkdir()
        bundle = Path(tmp) / "project.tar"
        archive(repo, bundle, ["HEAD"])
        with tarfile.open(bundle) as tar:
            tar.extractall(stage, filter="data")
        archive(rho, stage / "rho-source.tar", [
            "--prefix=rho-src/", "d8c4176f39844b637f874bee3952f61825bb5c36",
            "rho_agent", "pyproject.toml", "README.md", "LICENSE"])
        # Pass only the explicitly selected key through SkyPilot's secret channel.
        subprocess.run(["sky", "exec", "-d", "--workdir", str(stage), "--secret",
                        "RHO_AGENT_API_KEY", "laundry-motion", "bash scripts/run-practice.sh"],
                       env={**os.environ, "RHO_AGENT_API_KEY": key}, check=True)


if __name__ == "__main__":
    main()
