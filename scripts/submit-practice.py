"""Submit one gated lift + practice job using SkyPilot, then fetch its results."""
from datetime import datetime, timezone
import os
from pathlib import Path
import argparse
import json
import shutil
import subprocess
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import uuid

import sky
from dotenv import dotenv_values

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from foldkit.harnesses import (
    SUPPORTED_HARNESSES,
    api_key_env_name,
    default_model_for_harness,
    validate_harness_model_pair,
)
from foldkit.train_accounting import summarize_practice
from foldkit.train_variation import MODES as TRAIN_VARIATIONS, validate_pool

CLUSTER = "laundry-practice"
RHO_AGENT_REPO = "https://github.com/smith-nathanh/rho-agent.git"
RHO_AGENT_COMMIT = "4640915e37d371247dd8b153d61653c30dfba604"
RHO_AGENT_SPEC = f"rho-agent[anthropic] @ git+{RHO_AGENT_REPO}@{RHO_AGENT_COMMIT}"


def archive(repo, dest, args):
    subprocess.run(["git", "-C", str(repo), "archive", "-o", str(dest), *args], check=True)


def _load_api_key(key_name: str, env_file: Path | None, repo: Path) -> str:
    if env_file is not None:
        if not env_file.is_file():
            raise RuntimeError(f"--env-file not found: {env_file}")
        val = dotenv_values(env_file, interpolate=False).get(key_name)
        if not val:
            raise RuntimeError(f"{key_name} missing in {env_file}")
        return val
    if os.environ.get(key_name):
        return os.environ[key_name]
    for candidate in (repo / ".env", Path.home() / "proj/rho-agent/.env"):
        if candidate.is_file():
            val = dotenv_values(candidate, interpolate=False).get(key_name)
            if val:
                return val
    raise RuntimeError(
        f"{key_name} not found in environment, {repo / '.env'}, or ~/proj/rho-agent/.env "
        "(pass --env-file PATH or export the variable)"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-work", type=Path,
                        help="an earlier session's work/ folder to start the actor with")
    parser.add_argument("--replay-demos", type=Path,
                        help="replay this demonstrations file instead of running an agent")
    parser.add_argument("--eval-module",
                        help="run a frozen work/ Python module zero-shot across starts (no LLM; requires --prior-work)")
    parser.add_argument("--eval-suite", type=Path,
                        help="multi-garment JSON suite manifest for zero-shot --eval-module (no LLM)")
    parser.add_argument("--dev-output", type=Path,
                        help="optional DEV_OUTPUT.md: everything the library printed in each Dev trial")
    parser.add_argument("--dev-report", type=Path,
                        help="optional sanitized DEV_REPORT.md to hand to a practice Researcher session")
    parser.add_argument("--eval-agent", action="store_true",
                        help="single-episode held-out eval with fresh agent + frozen work/ (no resets, no consolidation)")
    parser.add_argument("--debug-session", action="store_true",
                        help="run the simulator with no agent, for an operator to drive over SSH")
    parser.add_argument("--garment", default="Top_Long_Seen_0", help="LeHome garment name")
    parser.add_argument("--kind", default="top_long",
                        choices=["top_long", "top_short", "pant_long", "pant_short"])
    parser.add_argument("--start-pose", type=float, nargs=6, metavar="N",
                        help="garment start for every episode: x y z roll pitch yaw")
    parser.add_argument("--starts", type=Path,
                        help="JSON list of garment starts, visited in order with optional per-start retries")
    parser.add_argument("--seeds", type=int, nargs="+", metavar="S",
                        help="varied per-episode random seeds for --garment (full workspace pose distribution)")
    parser.add_argument("--train-split", type=Path,
                        help="JSON train split (splits/train.json) for agent-driven multi-garment switching")
    parser.add_argument("--train-variation", choices=TRAIN_VARIATIONS, default="off",
                        help="vary Train pose, size and appearance (pose), or also garment proportions (shape)")
    parser.add_argument("--demos", type=Path,
                        help="demonstrations for the --train-split garments (scripts/extract-demos.py --pool), "
                             "replayable by the actor in practice")
    parser.add_argument("--seed-base", type=int, default=100,
                        help="first practice seed (standard seeds wrap within 100..899)")
    parser.add_argument("--episodes", type=int, default=None,
                        help="total episodes (defaults to 32 for --train-split, len(--starts)/len(--seeds), 1 for --eval-agent, else 4)")
    parser.add_argument("--budget", type=int, default=None,
                        help="action budget for this job only (defaults to 600 for Train or eval, else 1500)")
    parser.add_argument("--max-attempts-per-start", type=int, default=3,
                        help="max attempts on one start before advancing when --starts is used")
    parser.add_argument("--harness", default="rho-agent",
                        choices=list(SUPPORTED_HARNESSES),
                        help="coding-agent harness to drive the practice session")
    parser.add_argument("--harness-cmd", default="",
                        help="command template for --harness custom (supports {prompt_file}, {workspace}, {model})")
    parser.add_argument("--model", default=None,
                        help="model name (defaults per harness: claude-fable-5-2, gpt-6.2-sol, gemini-4-neon)")
    parser.add_argument("--reasoning-effort", default="medium", choices=["low", "medium", "high"])
    parser.add_argument("--consolidate", action="store_true",
                        help="also run the LLM consolidation turn after the scripted hand-over "
                             "(off by default; it costs model spend)")
    parser.add_argument("--no-consolidate", action="store_true",
                        help="deprecated no-op: consolidation is already off unless --consolidate is given")
    parser.add_argument("--env-file", type=Path, default=None,
                        help="path to .env holding OPENAI_API_KEY / ANTHROPIC_API_KEY "
                             "(defaults to env var, repo .env, then ~/proj/rho-agent/.env)")
    parser.add_argument("--rho-repo", type=Path, default=None,
                        help="optional local rho-agent git checkout to archive instead of installing from GitHub")
    parser.add_argument("--max-cost", type=float, default=8, help="model spend cap in USD")
    parser.add_argument("--local-smoke", action="store_true", help="short codex-local integration check")
    parser.add_argument("--local-seconds", type=int, help="remaining codex-local research time this round")
    parser.add_argument("--local-receipt", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--experience", type=Path, action="append", default=[],
                        help="prior Train experience/ directory (repeatable)")
    parser.add_argument("--dev-frames", type=Path, help="anonymized Dev contact sheets for practice")
    args = parser.parse_args()
    local = args.harness == "codex-local"
    if args.train_variation != "off":
        if (not args.train_split or args.eval_agent or args.eval_module or args.eval_suite
                or args.debug_session or args.replay_demos):
            parser.error("--train-variation requires Train practice with --train-split")
        if args.start_pose or args.starts or args.seeds or not 100 <= args.seed_base < 900:
            parser.error("--train-variation uses fresh pool starts with --seed-base in 100..899")
    if args.local_smoke and (not local or args.episodes != 4 or args.prior_work):
        parser.error("--local-smoke requires four codex-local episodes from scratch")
    if (args.local_seconds is not None or args.local_receipt) and (not local or args.local_smoke):
        parser.error("round timing arguments require regular codex-local practice")
    if local:
        if (not args.train_split or args.eval_agent or args.eval_module or args.eval_suite
                or args.debug_session or args.replay_demos or args.consolidate or args.harness_cmd):
            parser.error("codex-local supports Train practice only, without consolidation")
        from foldkit import codex_local
        if args.local_seconds is None:
            args.local_seconds = 900 if args.local_smoke else codex_local.WALL_SECONDS
        if not 0 < args.local_seconds <= codex_local.WALL_SECONDS:
            parser.error(f"--local-seconds must be in 1..{codex_local.WALL_SECONDS}")
        if args.local_receipt and args.local_receipt.exists():
            parser.error("a previous attempt already recorded research time at this path")
    if (args.experience or args.dev_frames) and (not args.train_split or args.eval_agent or
            args.eval_module or args.eval_suite or args.debug_session or args.replay_demos):
        parser.error("experience and Dev frames require Train practice")
    if args.model is None:
        args.model = default_model_for_harness(args.harness)
    if not (args.debug_session or args.replay_demos or args.eval_module or args.eval_suite):
        try:
            validate_harness_model_pair(args.harness, args.model)
        except ValueError as exc:
            parser.error(str(exc))
    poses = [args.start_pose] if args.start_pose else []
    if args.starts:
        poses = [entry["pose"] for entry in json.loads(args.starts.read_text())]
    if args.eval_agent:
        args.episodes = 1
        args.consolidate = False
    if args.episodes is None:
        if args.train_split:
            args.episodes = 32
        elif args.starts:
            args.episodes = len(poses)
        elif args.seeds:
            args.episodes = len(args.seeds)
        else:
            args.episodes = 4
    if args.budget is None:
        args.budget = 600 if (args.eval_module or args.eval_suite or args.eval_agent or args.train_split) else 1500
    if args.budget <= 0:
        parser.error("--budget must be positive")
    if any(len(pose) != 6 for pose in poses):
        parser.error("every start is six numbers")
    if args.prior_work and not args.prior_work.is_dir():
        parser.error(f"{args.prior_work} is not a folder")
    if args.eval_suite and not args.eval_module:
        parser.error("--eval-suite requires --eval-module")
    if (args.eval_module or args.eval_suite) and not args.prior_work:
        parser.error("--eval-module/--eval-suite requires --prior-work")
    if args.demos and not (args.train_split and args.demos.is_file()):
        parser.error("--demos needs --train-split and an existing file")
    if args.dev_report and not args.dev_report.is_file():
        parser.error(f"{args.dev_report} is not a file")
    if args.train_split:
        if not args.train_split.is_file():
            parser.error(f"{args.train_split} is not a file")
        raw_train = json.loads(args.train_split.read_text())
        garments_map = raw_train.get("garments") if isinstance(raw_train, dict) else None
        if not isinstance(garments_map, dict) or not any(garments_map.values()):
            parser.error(f"{args.train_split} must contain a non-empty 'garments' dict")
        if args.train_variation != "off":
            try:
                validate_pool(garments_map)
            except ValueError as exc:
                parser.error(str(exc))
        # Ensure initial lift check & sim boot use a garment from the train split.
        if args.kind not in garments_map or args.garment not in garments_map[args.kind]:
            first_kind = next(k for k, v in garments_map.items() if v)
            args.kind = first_kind
            args.garment = garments_map[first_kind][0]
    if local:
        codex_local.preflight()
    repo = Path(__file__).resolve().parents[1]
    key = ""
    if not local and not (args.debug_session or args.replay_demos or args.eval_module or args.eval_suite):
        key_name = api_key_env_name(args.harness, args.model)
        key = _load_api_key(key_name, args.env_file, repo)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "stage"
        stage.mkdir()
        bundle = Path(tmp) / "project.tar"
        archive(repo, bundle, ["HEAD"])
        with tarfile.open(bundle) as tar:
            tar.extractall(stage, filter="data")
        if args.train_variation != "off":
            # The VM receives HEAD. An older job script would silently ignore the setting.
            for module in ("train_variation", "train_garment", "garment_geometry", "placement", "variants"):
                if not (stage / "foldkit" / f"{module}.py").is_file():
                    parser.error(f"staged HEAD is missing foldkit/{module}.py for --train-variation")
        if args.rho_repo is not None:
            archive(args.rho_repo, stage / "rho-source.tar", [
                "--prefix=rho-src/", RHO_AGENT_COMMIT,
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
        if args.experience:
            with tarfile.open(stage / "experience.tar", "w") as tar:
                for directory in args.experience:
                    if not directory.is_dir():
                        parser.error(f"missing Train archive {directory}")
                    for meta in directory.glob("*/meta.json"):
                        for item in meta.parent.iterdir():
                            if item.is_file() and not item.is_symlink() and (
                                    item.name in ("meta.json", "start.json", "motion.json")
                                    or (item.suffix == ".z" and item.stem.isdecimal())):
                                tar.add(item, arcname=f"{meta.parent.name}/{item.name}")
        if args.dev_frames:
            with tarfile.open(stage / "dev-frames.tar", "w") as tar:
                for item in args.dev_frames.glob("*.jpg"):
                    if item.is_file() and not item.is_symlink():
                        tar.add(item, arcname=item.name)
        if args.dev_report:
            shutil.copy(args.dev_report, stage / "dev-report.md")
        if args.dev_output:
            shutil.copy(args.dev_output, stage / "dev-output.md")
        if args.train_split:
            shutil.copy(args.train_split, stage / "train-split.json")
        if args.demos:
            shutil.copy(args.demos, stage / "demos.json")
        eval_timeout = "240m"
        if args.eval_suite:
            raw_suite = json.loads(args.eval_suite.read_text())
            suite_len = len(raw_suite["tasks"]) if isinstance(raw_suite, dict) else len(raw_suite)
            if suite_len > 50:
                eval_timeout = "480m"
            shutil.copy(args.eval_suite, stage / "eval-suite.json")
            mode = "eval-suite"
        elif args.eval_module:
            mode = "eval-work"
        if args.debug_session:
            mode = "debug"
        if args.replay_demos:
            shutil.copy(args.replay_demos, stage / "demo-replay.json")
            mode = "replay"
        (stage / "job-mode").write_text(mode + "\n")
        run_tag = datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:6]
        task = sky.Task.from_yaml(str(repo / "sky/lehome-practice.yaml"))
        task.workdir = str(stage)
        task.update_envs({"LAUNDRY_GARMENT": args.garment, "LAUNDRY_KIND": args.kind,
                          "LAUNDRY_POSE": " ".join(repr(float(x)) for pose in poses for x in pose) or "seed",
                          "LAUNDRY_SEEDS": " ".join(str(s) for s in (args.seeds or [])),
                          "LAUNDRY_BUDGET": str(args.budget),
                          "LAUNDRY_EPISODES": str(args.episodes),
                          "LAUNDRY_MAX_ATTEMPTS_PER_START": str(args.max_attempts_per_start),
                          "LAUNDRY_HARNESS": args.harness,
                          **({"LAUNDRY_LOCAL_SECONDS": str(args.local_seconds)} if local else {}),
                          "LAUNDRY_HARNESS_CMD": args.harness_cmd,
                          "LAUNDRY_MODEL": args.model,
                          "LAUNDRY_REASONING_EFFORT": args.reasoning_effort,
                          "LAUNDRY_CONSOLIDATE": "1" if args.consolidate and not args.no_consolidate else "0",
                          "LAUNDRY_EVAL_MODULE": args.eval_module or "",
                          "LAUNDRY_HAS_DEV_REPORT": "1" if args.dev_report else "0",
                          "LAUNDRY_HAS_EXPERIENCE": "1" if args.experience else "0",
                          "LAUNDRY_HAS_DEV_FRAMES": "1" if args.dev_frames else "0",
                          "LAUNDRY_HAS_DEV_OUTPUT": "1" if args.dev_output else "0",
                          "LAUNDRY_PRACTICE_POOL": "1" if args.train_split else "0",
                          "LAUNDRY_TRAIN_VARIATION": args.train_variation,
                          "LAUNDRY_HAS_DEMOS": "1" if args.demos else "0",
                          "LAUNDRY_SEED_BASE": str(args.seed_base),
                          "LAUNDRY_EVAL_AGENT": "1" if args.eval_agent else "0",
                          "LAUNDRY_EVAL_TIMEOUT": eval_timeout,
                          "LAUNDRY_RESULTS_SUBDIR": run_tag,
                          "LAUNDRY_RHO_SPEC": "" if args.rho_repo is not None else RHO_AGENT_SPEC,
                          "LAUNDRY_MAX_COST": repr(args.max_cost)})
        if key:
            task.update_secrets({"RHO_AGENT_API_KEY": key})
        # The VM stops when idle. A stopped VM can restart only in its own zone,
        # so the results are copied here while it is still up.
        request = sky.launch(task, cluster_name=CLUSTER, idle_minutes_to_autostop=5 if local else 30)
        print("SkyPilot launch request:", request, flush=True)
        job, _ = sky.stream_and_get(request)
    print("Practice job:", job, flush=True)
    # Job numbers restart with each new cluster, so the date keeps runs apart.
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%MZ")
    dest = repo / "results" / f"{CLUSTER}-{stamp}-job-{job}"
    code = None
    local_result = None
    try:
        if local:
            stopped = Event()
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(codex_local.drive, CLUSTER, run_tag, args.model,
                                     args.reasoning_effort, stopped, dest / "local",
                                     seconds=args.local_seconds, smoke=args.local_smoke, receipt=args.local_receipt)
                try:
                    code = sky.tail_logs(CLUSTER, job, follow=True)
                finally:
                    stopped.set()
                    try:
                        local_result = future.result()
                    except Exception as error:
                        elapsed = 0
                        if args.local_receipt and args.local_receipt.is_file():
                            elapsed = json.loads(args.local_receipt.read_text())["research_seconds"]
                        local_result = dict(harness="codex-local", status="error", usage={},
                                            research_seconds=elapsed,
                                            fatal_error=f"Local driver failed: {error}")
        else:
            code = sky.tail_logs(CLUSTER, job, follow=True)
        print("Job exit code:", code, flush=True)
    finally:
        dest.mkdir(parents=True, exist_ok=True)
        res = subprocess.run(
            ["rsync", "-a", f"{CLUSTER}:laundry-work/results/{run_tag}/", f"{dest}/"],
            check=False,
        )
        if local_result is not None and not res.returncode:
            sessions = list(dest.glob("practice-*"))
            if len(sessions) != 1:
                raise RuntimeError("expected exactly one local practice handover")
            practice = sessions[0]
            status = practice / "local-status"
            if code != 0 or not status.is_file() or status.read_text().strip() != "completed":
                local_result.update(status="error", fatal_error="remote practice interrupted")
            elif args.local_smoke and not local_result.get("fatal_error"):
                failure = codex_local.smoke_failure(dest / "local/codex.jsonl", practice / "episode.jsonl")
                if failure:
                    local_result.update(status="error", fatal_error=failure)
            (practice / "agent-result.json").write_text(json.dumps(local_result, indent=2))
        if res.returncode == 0:
            print("Results copied to", dest, flush=True)
            if args.train_split:
                for session in dest.glob("practice-*"):
                    counts = summarize_practice([session])
                    counts["train_variation"] = args.train_variation
                    (session / "train-summary.json").write_text(json.dumps(counts, indent=2))
                    print("Train session:", counts, flush=True)
        elif code == 0:
            raise SystemExit(f"Failed to rsync results from {run_tag} (exit code {res.returncode})")
        else:
            print(f"Warning: rsync from {run_tag} failed (exit code {res.returncode})", flush=True)
    if local_result and local_result.get("fatal_error"):
        raise SystemExit(local_result["fatal_error"])
    if code:
        raise SystemExit(f"Job failed with exit code {code}")


if __name__ == "__main__":
    main()
