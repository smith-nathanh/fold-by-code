"""Bounded local Codex practice. Only the supervisor runs physics and evaluation."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import sys
import tempfile

from ..fidelity.eligibility import current_status
from .policy import HERE, preflight
from .run import VERSION, digest, manifest, save, starter, trial


def command(work):
    """Use the same local CLI permission model as foldkit.codex_local, without SSH."""
    reads = {str(Path(p).resolve()) for p in (sys.prefix, sys.base_prefix)}
    roots = ','.join(json.dumps(p)+'="read"' for p in sorted(reads))
    env = dict(PATH=f"{Path(sys.executable).parent}:/usr/bin:/bin", HOME=str(work),
               TMPDIR=str(work/"tmp"), CUDA_VISIBLE_DEVICES="")
    settings = [
        'forced_login_method="chatgpt"', 'approval_policy="never"', 'web_search="disabled"',
        'default_permissions="practice"',
        'permissions.practice.filesystem={":minimal"="read",":workspace_roots"={ "."="write" },'+roots+'}',
        'permissions.practice.network.enabled=false',
        'shell_environment_policy.inherit="none"',
        'shell_environment_policy.set={'+','.join(k+'='+json.dumps(v) for k, v in env.items())+'}',
    ]
    return ["codex", "exec", "--json", "--ephemeral", "--ignore-user-config", "--ignore-rules",
            "--skip-git-repo-check", "-C", str(work),
            *(part for setting in settings for part in ("-c", setting)), "-"]


def invoke(work, log, seconds):
    env = {k:os.environ[k] for k in ("HOME", "USER", "LOGNAME", "PATH", "LANG", "TMPDIR",
                                     "CODEX_HOME") if k in os.environ}
    prompt = "Read TASK.md. Choose and prepare the next extraction experiment. Save request.json."
    with log.open("wb") as stream:
        child = subprocess.Popen(command(work), stdin=subprocess.PIPE, stdout=stream,
                                 stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            child.communicate(prompt.encode(), timeout=seconds)
        except BaseException:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)
            child.wait()
            raise
        if child.returncode:
            raise RuntimeError(f"Codex exited {child.returncode}, see {log}")


def read_submission(path):
    s = path.lstat()
    if not stat.S_ISREG(s.st_mode) or s.st_nlink != 1 or s.st_size > 65536:
        raise ValueError(f"expected a regular file of at most 64 KiB: {path.name}")
    return path.read_text()


def request(work):
    req = json.loads(read_submission(work/"request.json"))
    if isinstance(req, dict) and set(req) == {"finish"} and req["finish"] is True:
        return None
    if (not isinstance(req, dict) or set(req) != {"index"} or type(req["index"]) is not int
            or not 0 <= req["index"] < 100):
        raise ValueError("expected practice index 0..99 or finish")
    return dict(index=req["index"], source=read_submission(work/"policy.py"),
                notes=read_submission(work/"notes.md"))


def prepare(work, root, history, budget):
    (work/"tmp").mkdir()
    (work/"archive").mkdir()
    for name in ("TASK.md", "worker.py"):
        shutil.copyfile(HERE/name, work/name)
    save(work/"history.json", dict(remaining=budget-len(history), attempts=history))
    for j in range(len(history)):
        shutil.copyfile(root/f"{j:03d}"/"policy.py", work/"archive"/f"{j:03d}.py")
    if history:
        last = root/f"{len(history)-1:03d}"
        (work/"previous").mkdir()
        save(work/"previous"/"score.json", history[-1])
        for name in ("start.png", "end.png", "start.npz", "replay.jpg"):
            if (last/name).exists():
                shutil.copyfile(last/name, work/"previous"/name)
        shutil.copyfile(last/"policy.py", work/"policy.py")
        (work/"notes.md").write_text(history[-1]["notes"])
    else:
        shutil.copyfile(root/"starter.py", work/"policy.py")
        (work/"notes.md").touch()


def practice(root, budget, seconds, launch=invoke, simulate=trial):
    manifest()
    config = dict(benchmark=VERSION, budget=budget, turn_seconds=seconds,
                  loads_sha256=digest((HERE/"loads.json").read_text()))
    if (root/"config.json").exists():
        if json.loads((root/"config.json").read_text()) != config:
            raise ValueError("resume with the original practice budget, version and split")
    else:
        (root/"starter.py").write_text(starter())
        save(root/"config.json", config)
    history = []
    for j in range(budget):
        ticket = root/f"request-{j:03d}.json"
        if not ticket.exists():
            with tempfile.TemporaryDirectory(prefix="yam-practice-") as tmp:
                work = Path(tmp).resolve()
                prepare(work, root, history, budget)
                launch(work, root/f"codex-{j:03d}.log", seconds)
                req = request(work)
                if req is None and not history:
                    raise ValueError("at least one trial required")
                save(ticket, req)
        req = json.loads(ticket.read_text())
        if req is None:
            break
        folder = root/f"{j:03d}"
        if (folder/"score.json").exists():
            result = json.loads((folder/"score.json").read_text())
        elif folder.exists():
            # A killed experiment has spent its slot. Do not silently try it again.
            result = dict(index=req["index"], split="practice", success=False,
                          policy_sha256=digest(req["source"]), error="interrupted")
            (folder/"policy.py").write_text(req["source"])
            save(folder/"score.json", result)
        else:
            result = simulate(folder, "practice", req["index"], req["source"])
        if (result["policy_sha256"] != digest(req["source"]) or result["split"] != "practice"
                or result["index"] != req["index"]):
            raise ValueError("practice result does not match request")
        # Keep only the public practice index in the next agent workspace.
        public = {k:v for k, v in current_status(result).items() if k != "seed"}
        history.append(dict(public, notes=req["notes"]))
        save(root/"history.json", history)
        print(f"attempt {j+1}/{budget} load {req['index']} success={result['success']}", flush=True)
    source = (root/f"{len(history)-1:03d}"/"policy.py").read_text()
    if digest(source) != history[-1]["policy_sha256"]:
        raise ValueError("tested policy changed")
    (root/"frozen.py").write_text(source)
    save(root/"final.json", dict(attempts=len(history), policy_sha256=digest(source),
                                 successes=sum(r["success"] for r in history)))


def check_cli():
    preflight()
    if not Path("results/yam-4310/yam_linear_4310.xml").is_file():
        raise RuntimeError("run the YAM setup script first")
    status = subprocess.run(["codex", "login", "status"], text=True, capture_output=True, timeout=15)
    if status.returncode or "logged in using chatgpt" not in (status.stdout+status.stderr).lower():
        raise RuntimeError("log into the local Codex CLI with ChatGPT")
    help_text = subprocess.check_output(["codex", "exec", "--help"], text=True, timeout=15)
    for flag in ("--ignore-user-config", "--ignore-rules", "--ephemeral", "--skip-git-repo-check"):
        if flag not in help_text:
            raise RuntimeError(f"installed Codex lacks {flag}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--budget", type=int, default=3, choices=range(1, 101), metavar="1..100")
    p.add_argument("--turn-seconds", type=int, default=600)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="check local tools without a model call")
    mode.add_argument("--launch", action="store_true", help="consume local Codex allowance")
    args = p.parse_args()
    if not 1 <= args.turn_seconds <= 3600:
        p.error("turn seconds must be in 1..3600")
    if args.check or args.launch:
        check_cli()
    if args.check:
        print("Local Codex, ChatGPT login, model asset and CPU policy worker checked.")
        return
    if not args.launch:
        print(f"Preview only. {args.budget} practice attempts, {args.turn_seconds}s per Codex turn."
              " CPU simulation only. No held-out evaluation.")
        return
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        practice(args.output, args.budget, args.turn_seconds)


if __name__ == "__main__":
    main()
