"""Submit one gated lift + practice job to the existing SkyPilot cluster."""
from pathlib import Path
import subprocess
import tarfile
import tempfile

import sky
from dotenv import dotenv_values


def archive(repo, dest, args):
    subprocess.run(["git", "-C", str(repo), "archive", "-o", str(dest), *args], check=True)


def main():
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
        task = sky.Task.from_yaml(str(repo / "sky/lehome-practice.yaml"))
        task.workdir = str(stage)
        task.update_secrets({"RHO_AGENT_API_KEY": key})
        request = sky.launch(task, cluster_name="laundry-motion", idle_minutes_to_autostop=10)
        print("SkyPilot launch request:", request, flush=True)
        job, _ = sky.get(request)
        print("Practice job:", job, flush=True)


if __name__ == "__main__":
    main()
