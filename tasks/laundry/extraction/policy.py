"""Fixed action protocol and isolated local NumPy controller."""
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from .worker import Camera, pack

HERE = Path(__file__).resolve().parent
MAX_PLANS = 12
MAX_MOVES = 48
MAX_TICKS = 7500


class PolicyError(Exception):
    pass


def sandbox():
    if sys.platform != "darwin" or sys.prefix == sys.base_prefix:
        raise RuntimeError("generated policies require macOS sandbox-exec and the isolated laundry venv")
    roots = ["/System", "/usr/lib", "/usr/share", "/private/var/db/timezone",
             str(Path(sys.prefix).resolve()), str(Path(sys.base_prefix).resolve())]
    reads = " ".join(f"(subpath {json.dumps(path)})" for path in roots)
    profile = f"""(version 1)
(deny default)
(allow process-exec (literal {json.dumps(str(Path(sys.executable).resolve()))}))
(allow file-read-metadata sysctl-read mach-lookup)
(allow file-map-executable file-read* {reads} (literal "/") (literal "/usr") (literal "/dev/random") (literal "/dev/urandom") (literal "/dev/null"))
(allow file-write* (literal "/dev/null"))
"""
    return ["/usr/bin/sandbox-exec", "-p", profile, sys.executable, "-IB", "-c",
            (HERE / "worker.py").read_text()]


def decide(source, view, step):
    buf = io.BytesIO()
    np.savez(buf, **pack(view))
    payload = json.dumps([source, step]).encode()+b"\n"+buf.getvalue()
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        try:
            run = subprocess.run(sandbox(), input=payload, cwd="/", stdout=out, stderr=err,
                                 env={"OPENBLAS_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""},
                                 timeout=12)
        except subprocess.TimeoutExpired as exc:
            raise PolicyError("controller timeout") from exc
        err.seek(0)
        message = err.read(65536).decode(errors="replace")
        if "sandbox_apply:" in message or "sandbox-exec:" in message:
            raise RuntimeError(message)
        if run.returncode:
            raise PolicyError(message[-1200:] or f"worker exited {run.returncode}")
        out.seek(0)
        try:
            return json.loads(out.read(65536))
        except (ValueError, RecursionError) as exc:
            raise PolicyError("act must return a list and leave stdout empty") from exc


def preflight():
    """Check the isolated worker before spending time on a drop or a Codex turn."""
    cam = Camera(np.zeros((2, 2, 3), np.uint8), np.ones((2, 2)), np.eye(3), np.eye(4))
    view = dict(cameras=(cam, cam, cam), time=.6, qpos=np.zeros(16),
                qvel=np.zeros(16), command=np.zeros((2, 5)))
    source = """def act(view, step):
    assert view['cameras'][0].points(0, 0)[2] == 1.
    return []"""
    if decide(source, view, 0) != []:
        raise RuntimeError("worker check failed")


def validate(plan, moves, ticks):
    if not isinstance(plan, list) or len(plan)+moves > MAX_MOVES:
        raise PolicyError("expected list within 48-move budget")
    valid = []
    for row in plan:
        try:
            seconds, target = row
            if type(seconds) not in (int, float) or not 0 < seconds <= 15:
                raise ValueError
            cmd = np.asarray(target)
            if cmd.dtype.kind not in "iuf":
                raise ValueError
            cmd = cmd.astype(float)
            if cmd.shape != (2, 5) or not np.isfinite(cmd).all():
                raise ValueError
            if (np.any(cmd[:, 3] < 0) or np.any(cmd[:, 3] > .095)
                    or np.any(abs(cmd[:, :3]) > 1) or np.any(abs(cmd[:, 4]) > np.pi)):
                raise ValueError
            n = round(seconds*500)
            if n < 1 or abs(n/500-seconds) > 1e-8 or ticks+n > MAX_TICKS:
                raise ValueError
        except (TypeError, ValueError, OverflowError) as exc:
            raise PolicyError("invalid duration, target or 15 s budget exceeded") from exc
        ticks += n
        valid.append((n, cmd))
    return valid
