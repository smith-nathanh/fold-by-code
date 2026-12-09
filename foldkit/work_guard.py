"""Track and enforce simulator-verified control code in work/.

During practice, every /actor/submit snapshots the non-test Python control files
in work/ into an evaluator-owned store (and an optional initial baseline
snapshot records inherited --prior-work so rolling back to the inherited library stays valid).
After the agent and consolidator finish, `enforce` checks whether the final
control files in work/ match ANY snapshot that actually executed on the
simulator (or the initial baseline), reverting blind post-episode edits while
preserving README.md, STATE.md, fixtures/, and offline tests.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys


SKIP_DIRS = {".git", "__pycache__", "tests", "fixtures", ".pytest_cache"}

_READ_AS_USER_SCRIPT = """
import base64, json, os, stat, sys
from pathlib import Path

SKIP = {".git", "__pycache__", "tests", "fixtures", ".pytest_cache"}
root = Path(sys.argv[1])
out = {}
def raise_read_error(error):
    raise error

if len(sys.argv) > 2 or root.is_dir():
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(root, dir_flags)
    # Check and descend in the reader process. The evaluator may not have
    # access to the actor's 0700 checkout, and path checks before opening
    # would let a directory be replaced by a symlink between the two.
    for part in sys.argv[2:]:
        if part in ("", ".", "..") or "/" in part:
            raise ValueError("invalid checkout directory component")
        child = os.open(part, dir_flags, dir_fd=fd)
        os.close(fd)
        fd = child
    for dirpath, dirnames, filenames, parent in os.fwalk(
            ".", dir_fd=fd, follow_symlinks=False, onerror=raise_read_error):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP)
        for name in sorted(filenames):
            if not name.endswith(".py") or name.startswith("test_") or name.endswith("_test.py"):
                continue
            if not stat.S_ISREG(os.stat(name, dir_fd=parent, follow_symlinks=False).st_mode):
                continue
            file_fd = os.open(name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=parent)
            with os.fdopen(file_fd, "rb") as stream:
                if stat.S_ISREG(os.fstat(file_fd).st_mode):
                    out[(Path(dirpath) / name).as_posix()] = base64.b64encode(stream.read()).decode("ascii")
    os.close(fd)
json.dump(out, sys.stdout)
"""


def is_control_file(rel: Path) -> bool:
    if rel.suffix != ".py":
        return False
    if any(part in SKIP_DIRS for part in rel.parts[:-1]):
        return False
    name = rel.name
    if name.startswith("test_") or name.endswith("_test.py"):
        return False
    return True


def _has_symlink_component(root: Path, rel: Path) -> bool:
    cur = root
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            return True
    return False


def control_files(work_dir: Path, read_as_user: str | None = None, *,
                  subdirs: tuple[str, ...] = ()) -> dict[str, bytes]:
    """Read all non-symlink, non-test control .py files under work_dir."""
    work_dir = Path(work_dir)
    if read_as_user or subdirs:
        # sys.executable may live inside a 0700 home venv unreadable to read_as_user;
        # prefer world-executable system python3 since _READ_AS_USER_SCRIPT is stdlib-only.
        py = "/usr/bin/python3" if Path("/usr/bin/python3").exists() else sys.executable
        prefix = ["sudo", "-n", "-u", read_as_user] if read_as_user else []
        proc = subprocess.run(
            [*prefix, py, "-c", _READ_AS_USER_SCRIPT, str(work_dir.absolute()), *subdirs],
            cwd="/",
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"work_guard read_as_user={read_as_user!r} failed (rc={proc.returncode}): "
                f"{(proc.stderr or proc.stdout).strip()}"
            )
        raw = json.loads(proc.stdout or "{}")
        return {k: base64.b64decode(v) for k, v in sorted(raw.items())}

    out: dict[str, bytes] = {}
    if not work_dir.is_dir():
        return out
    for p in sorted(work_dir.rglob("*.py")):
        rel = p.relative_to(work_dir)
        if not is_control_file(rel):
            continue
        if _has_symlink_component(work_dir, rel) or not p.is_file():
            continue
        out[rel.as_posix()] = p.read_bytes()
    return out


def control_digest(files: dict[str, bytes]) -> str:
    h = hashlib.sha256()
    for rel, data in sorted(files.items()):
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(hashlib.sha256(data).digest())
        h.update(b"\n")
    return h.hexdigest()


def _safe_write_under(root: Path, rel_str: str, data: bytes) -> None:
    """Write data to root/rel_str without ever following a symlink outside root."""
    root_resolved = root.resolve()
    rel = Path(rel_str)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"unsafe relative path: {rel_str}")
    cur = root
    for part in rel.parts[:-1]:
        cur = cur / part
        if cur.is_symlink():
            cur.unlink()
        cur.mkdir(exist_ok=True)
    dest = root / rel
    if dest.is_symlink():
        dest.unlink()
    if not dest.parent.resolve().is_relative_to(root_resolved):
        raise ValueError(f"resolved path escapes work_dir: {dest}")
    dest.write_bytes(data)


class SnapshotStore:
    """Evaluator-side record of control-code snapshots verified in Isaac Sim."""

    def __init__(self, store_dir: Path):
        self.store_dir = Path(store_dir)
        self.manifest = self.store_dir / "verified.jsonl"

    def record(
        self,
        work_dir: Path,
        *,
        episode: int,
        step: int,
        read_as_user: str | None = None,
        allow_empty: bool = True,
        subdirs: tuple[str, ...] = (),
    ) -> str | None:
        files = control_files(work_dir, read_as_user=read_as_user, subdirs=subdirs)
        if not files and not allow_empty:
            return None
        digest = control_digest(files)
        snap_dir = self.store_dir / digest
        if not snap_dir.is_dir():
            snap_dir.mkdir(parents=True, exist_ok=True)
            for rel, data in files.items():
                _safe_write_under(snap_dir, rel, data)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        entry = {
            "digest": digest,
            "episode": episode,
            "step": step,
            "files": sorted(files),
        }
        with self.manifest.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        return digest

    def load_records(self) -> list[dict]:
        if not self.manifest.is_file():
            return []
        return [
            json.loads(line)
            for line in self.manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def enforce(self, work_dir: Path, *, commit: bool = True) -> dict:
        work_dir = Path(work_dir)
        records = self.load_records()
        if not records:
            return {"status": "no_verified_snapshots", "reverted": False}
        verified_digests = {r["digest"] for r in records}
        current = control_files(work_dir)
        # Also remove any control-named symlinks before hashing/comparing.
        symlinks_present = []
        if work_dir.is_dir():
            for p in sorted(work_dir.rglob("*.py")):
                rel = p.relative_to(work_dir)
                if is_control_file(rel) and _has_symlink_component(work_dir, rel):
                    symlinks_present.append(rel.as_posix())
        cur_digest = control_digest(current)
        if cur_digest in verified_digests and not symlinks_present:
            return {
                "status": "verified",
                "reverted": False,
                "digest": cur_digest,
                "verified_count": len(verified_digests),
            }

        # Prefer the latest non-empty verified snapshot if any exists; otherwise latest record.
        non_empty = [r for r in records if r.get("files")]
        last = non_empty[-1] if non_empty else records[-1]
        snap_dir = self.store_dir / last["digest"]
        snap_files = control_files(snap_dir)

        for rel_str in symlinks_present:
            target = work_dir / rel_str
            if target.is_symlink():
                target.unlink()
        for rel in list(current):
            if rel not in snap_files:
                target = work_dir / rel
                if target.is_symlink() or target.is_file():
                    target.unlink()
        for rel, data in snap_files.items():
            _safe_write_under(work_dir, rel, data)

        committed = False
        git_error = None
        if commit and (work_dir / ".git").exists():
            git_base = [
                "git",
                "-c", f"safe.directory={work_dir.resolve()}",
                "-c", "core.hooksPath=/dev/null",
                "-c", "core.fsmonitor=false",
                "-c", "core.autocrlf=false",
                "-c", "user.name=foldkit-guard",
                "-c", "user.email=foldkit-guard@local",
                "-C", str(work_dir),
            ]
            git_env = {
                "PATH": "/usr/local/bin:/usr/bin:/bin",
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_TERMINAL_PROMPT": "0",
            }
            try:
                subprocess.run([*git_base, "add", "-A"], env=git_env, check=True, capture_output=True)
                diff = subprocess.run([*git_base, "diff", "--cached", "--quiet"], env=git_env)
                if diff.returncode != 0:
                    subprocess.run(
                        [
                            *git_base, "commit", "--no-verify", "-q", "-m",
                            f"Revert untested post-episode control edits to verified episode {last['episode']} snapshot",
                        ],
                        env=git_env,
                        check=True,
                        capture_output=True,
                    )
                    committed = True
            except subprocess.CalledProcessError as exc:
                git_error = (exc.stderr or b"").decode(errors="replace").strip() or repr(exc)

        out = {
            "status": "reverted_untested",
            "reverted": True,
            "untested_digest": cur_digest,
            "restored_digest": last["digest"],
            "restored_episode": last["episode"],
            "restored_step": last["step"],
            "committed": committed,
        }
        if symlinks_present:
            out["removed_symlinks"] = symlinks_present
        if git_error:
            out["git_error"] = git_error
        return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["baseline", "enforce"])
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--store-dir", type=Path, required=True)
    parser.add_argument("--read-as-user", default=None)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--no-commit", action="store_true")
    args = parser.parse_args()
    store = SnapshotStore(args.store_dir)
    if args.action == "baseline":
        digest = store.record(
            args.work_dir,
            episode=-1,
            step=0,
            read_as_user=args.read_as_user,
            allow_empty=False,
        )
        result = {"status": "baseline_recorded" if digest else "baseline_empty", "digest": digest}
    else:
        result = store.enforce(args.work_dir, commit=not args.no_commit)
    if args.report is not None:
        args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
