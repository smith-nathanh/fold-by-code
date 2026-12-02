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
    parser.add_argument("--eval-module",
                        help="run a frozen work/ Python module zero-shot across starts (no LLM; requires --prior-work)")
    parser.add_argument("--debug-session", action="store_true",
                        help="run the simulator with no agent, for an operator to drive over SSH")
    parser.add_argument("--garment", default="Top_Long_Seen_0", help="LeHome garment name")
    parser.add_argument("--kind", default="top_long",
                        choices=["top_long", "top_short", "pant_long", "pant_short"])
    parser.add_argument("--start-pose", type=float, nargs=6, metavar="N",
                        help="garment start for every episode: x y z roll pitch yaw")
    parser.add_argument("--starts", type=Path,
                        help="JSON list of garment starts, visited in order with optional per-start retries")
    parser.add_argument("--episodes", type=int, default=None,
                        help="total episodes (defaults to len(--starts), or 4 without --starts)")
    parser.add_argument("--budget", type=int, default=1500,
                        help="action budget per episode")
    parser.add_argument("--max-attempts-per-start", type=int, default=3,
                        help="max attempts on one start before advancing when --starts is used")
    parser.add_argument("--model", default="gpt-6.2-sol",
                        choices=["gpt-6.2-sol", "gpt-6.2-astra", "claude-fable-5-2"])
    parser.add_argument("--reasoning-effort", default="medium", choices=["low", "medium", "high"])
    parser.add_argument("--no-consolidate", action="store_true",
                        help="skip the post-episode work/ consolidation turn")
    parser.add_argument("--max-cost", type=float, default=8, help="model spend cap in USD")
    args = parser.parse_args()
    poses = [args.start_pose] if args.start_pose else []
    if args.starts:
        poses = [entry["pose"] for entry in json.loads(args.starts.read_text())]
    if args.episodes is None:
        args.episodes = len(poses) if args.starts else 4
    if any(len(pose) != 6 for pose in poses):
        parser.error("every start is six numbers")
    if args.prior_work and not args.prior_work.is_dir():
        parser.error(f"{args.prior_work} is not a folder")
    if args.eval_module and not args.prior_work:
        parser.error("--eval-module requires --prior-work")
    repo = Path(__file__).resolve().parents[1]
    rho = Path.home() / "proj/rho-agent"
    key = ""
    if not (args.debug_session or args.replay_demos or args.eval_module):
        key_name = "ANTHROPIC_API_KEY" if args.model.startswith("claude-") else "OPENAI_API_KEY"
        key = dotenv_values(rho / ".env", interpolate=False).get(key_name)
        if not key:
            raise RuntimeError(f"{key_name} missing in {rho / '.env'}")
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "stage"
        stage.mkdir()
        bundle = Path(tmp) / "project.tar"
        archive(repo, bundle, ["HEAD"])
        with tarfile.open(bundle) as tar:
            tar.extractall(stage, filter="data")
        archive(rho, stage / "rho-source.tar", [
            "--prefix=rho-src/", "4640915e37d371247dd8b153d61653c30dfba604",
            "rho_agent", "pyproject.toml", "README.md", "LICENSE"])
        # The VM keeps files from earlier jobs, so every job states its mode here
        # and the job script ignores staged files the mode does not name.
        mode = "practice"
        if args.prior_work:
            # Archive prior-work into a tar so SkyPilot's workdir sync preserves
            # work/.git (and avoids merging with files from earlier jobs on the VM).
            with tarfile.open(stage / "prior-work.tar", "w") as tar:
                tar.add(args.prior_work, arcname="prior-work")
            mode = "practice-prior-work"
        if args.eval_module:
            mode = "eval-work"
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
                          "LAUNDRY_BUDGET": str(args.budget),
                          "LAUNDRY_EPISODES": str(args.episodes),
                          "LAUNDRY_MAX_ATTEMPTS_PER_START": str(args.max_attempts_per_start),
                          "LAUNDRY_MODEL": args.model,
                          "LAUNDRY_REASONING_EFFORT": args.reasoning_effort,
                          "LAUNDRY_CONSOLIDATE": "0" if args.no_consolidate else "1",
                          "LAUNDRY_EVAL_MODULE": args.eval_module or "",
                          "LAUNDRY_MAX_COST": repr(args.max_cost)})
        if key:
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
