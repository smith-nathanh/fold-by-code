"""Submit one gated lift + practice job using SkyPilot, then fetch its results."""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import json
import shutil
import subprocess
import tarfile
import tempfile

import sky
from dotenv import dotenv_values

CLUSTER = "laundry-practice"


def archive(repo, dest, args):
    subprocess.run(["git", "-C", str(repo), "archive", "-o", str(dest), *args], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-work", type=Path,
                        help="an earlier session's work/ folder to start the actor with")
    parser.add_argument("--replay-demos", type=Path,
                        help="replay this demonstrations file instead of running an agent")
    parser.add_argument("--debug-session", action="store_true",
                        help="run the simulator with no agent, for an operator to drive over SSH")
    parser.add_argument("--garment", default="Top_Long_Seen_0", help="LeHome garment name")
    parser.add_argument("--kind", default="top_long",
                        choices=["top_long", "top_short", "pant_long", "pant_short"])
    parser.add_argument("--start-pose", type=float, nargs=6, metavar="N",
                        help="garment start for every episode: x y z roll pitch yaw")
    parser.add_argument("--starts", type=Path,
                        help="JSON list of garment starts, one episode from each in order")
    parser.add_argument("--episodes", type=int, default=4, help="ignored with --starts")
    parser.add_argument("--model", default="gpt-6.2-sol", choices=["gpt-6.2-sol", "gpt-6.2-astra"])
    parser.add_argument("--max-cost", type=float, default=8, help="model spend cap in USD")
    args = parser.parse_args()
    poses = [args.start_pose] if args.start_pose else []
    if args.starts:
        poses = [entry["pose"] for entry in json.loads(args.starts.read_text())]
        args.episodes = len(poses)
    if any(len(pose) != 6 for pose in poses):
        parser.error("every start is six numbers")
    if args.prior_work and not args.prior_work.is_dir():
        parser.error(f"{args.prior_work} is not a folder")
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
        # The VM keeps files from earlier jobs, so every job states its mode here
        # and the job script ignores staged files the mode does not name.
        mode = "practice"
        if args.prior_work:
            shutil.copytree(args.prior_work, stage / "prior-work")
            mode = "practice-prior-work"
        if args.debug_session:
            mode = "debug"
        if args.replay_demos:
            shutil.copy(args.replay_demos, stage / "demo-replay.json")
            mode = "replay"
        (stage / "job-mode").write_text(mode + "\n")
        task = sky.Task.from_yaml(str(repo / "sky/lehome-practice.yaml"))
        task.workdir = str(stage)
        task.update_envs({"LAUNDRY_GARMENT": args.garment, "LAUNDRY_KIND": args.kind,
                          "LAUNDRY_POSE": " ".join(repr(float(x)) for pose in poses for x in pose) or "seed",
                          "LAUNDRY_EPISODES": str(args.episodes), "LAUNDRY_MODEL": args.model,
                          "LAUNDRY_MAX_COST": repr(args.max_cost)})
        task.update_secrets({"RHO_AGENT_API_KEY": key})
        # The VM stops when idle. A stopped VM can restart only in its own zone,
        # so the results are copied here while it is still up.
        request = sky.launch(task, cluster_name=CLUSTER, idle_minutes_to_autostop=30)
        print("SkyPilot launch request:", request, flush=True)
        job, _ = sky.stream_and_get(request)
    print("Practice job:", job, flush=True)
    # Job numbers restart with each new cluster, so the date keeps runs apart.
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%MZ")
    dest = repo / "results" / f"{CLUSTER}-{stamp}-job-{job}"
    try:
        code = sky.tail_logs(CLUSTER, job, follow=True)
        print("Job exit code:", code, flush=True)
    finally:
        dest.mkdir(parents=True, exist_ok=True)
        subprocess.run(["rsync", "-a", f"{CLUSTER}:laundry-work/results/", f"{dest}/"], check=True)
        print("Results copied to", dest, flush=True)
    if code:
        raise SystemExit(f"Job failed with exit code {code}")


if __name__ == "__main__":
    main()
