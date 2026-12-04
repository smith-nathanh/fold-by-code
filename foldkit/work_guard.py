"""Track and enforce simulator-verified control code in work/.

During practice, every /actor/submit snapshots the non-test Python control files
in work/ into an evaluator-owned store. After the agent and consolidator finish,
`enforce` checks whether the final control files in work/ match ANY snapshot
that actually executed on the simulator during the session (allowing clean
rollbacks to earlier verified commits, while reverting blind post-episode edits).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile


SKIP_DIRS = {".git", "__pycache__", "tests", "fixtures", ".pytest_cache"}


def is_control_file(rel: Path) -> bool:
    if rel.suffix != ".py":
        return False
    if any(part in SKIP_DIRS for part in rel.parts[:-1]):
        return False
    name = rel.name
    if name.startswith("test_") or name.endswith("_test.py"):
        return False
    return True


def control_files(work_dir: Path, read_as_user: str | None = None) -> dict[str, bytes]:
    """Read all non-test control .py files under work_dir as {posix_relpath: bytes}."""
    if read_as_user:
        proc = subprocess.run(
            [
                "sudo", "-n", "-u", read_as_user,
                "tar", "-cf", "-", "-C", str(work_dir),
                "--exclude=.git", "--exclude=__pycache__", "--exclude=fixtures", ".",
            ],
            capture_output=True,
            check=True,
        )
        out: dict[str, bytes] = {}
        with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:") as tar:
            for member in tar.getmembers():
                if not member.isfile():
                    continue
                rel = Path(member.name)
                if rel.parts and rel.parts[0] == ".":
                    rel = Path(*rel.parts[1:])
                if not rel.parts or not is_control_file(rel):
                    continue
                fh = tar.extractfile(member)
                if fh is not None:
                    out[rel.as_posix()] = fh.read()
        return dict(sorted(out.items()))

    out = {}
    if not work_dir.is_dir():
        return out
    for p in sorted(work_dir.rglob("*.py")):
        if not p.is_file():
            continue
        rel = p.relative_to(work_dir)
        if is_control_file(rel):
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
    ) -> str | None:
        files = control_files(work_dir, read_as_user=read_as_user)
        if not files:
            return None
        digest = control_digest(files)
        snap_dir = self.store_dir / digest
        if not snap_dir.is_dir():
            snap_dir.mkdir(parents=True, exist_ok=True)
            for rel, data in files.items():
                dest = snap_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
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
        records = self.load_records()
        if not records:
            return {"status": "no_verified_snapshots", "reverted": False}
        verified_digests = {r["digest"] for r in records}
        current = control_files(work_dir)
        cur_digest = control_digest(current)
        if cur_digest in verified_digests:
            return {
                "status": "verified",
                "reverted": False,
                "digest": cur_digest,
                "verified_count": len(verified_digests),
            }

        # Untested edits found in control files: restore the latest simulator-verified snapshot
        # while preserving README.md, STATE.md, fixtures/, and offline tests.
        last = records[-1]
        snap_dir = self.store_dir / last["digest"]
        snap_files = control_files(snap_dir)
        for rel in list(current):
            if rel not in snap_files:
                target = work_dir / rel
                if target.is_file():
                    target.unlink()
        for rel, data in snap_files.items():
            dest = work_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)

        committed = False
        if commit and (work_dir / ".git").is_dir():
            subprocess.run(["git", "-C", str(work_dir), "add", "-A"], check=True)
            diff = subprocess.run(["git", "-C", str(work_dir), "diff", "--cached", "--quiet"])
            if diff.returncode != 0:
                subprocess.run(
                    [
                        "git", "-C", str(work_dir), "commit", "-q", "-m",
                        f"Revert untested post-episode control edits to verified episode {last['episode']} snapshot",
                    ],
                    check=True,
                )
                committed = True

        return {
            "status": "reverted_untested",
            "reverted": True,
            "untested_digest": cur_digest,
            "restored_digest": last["digest"],
            "restored_episode": last["episode"],
            "restored_step": last["step"],
            "committed": committed,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["enforce"])
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--store-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--no-commit", action="store_true")
    args = parser.parse_args()
    result = SnapshotStore(args.store_dir).enforce(args.work_dir, commit=not args.no_commit)
    if args.report is not None:
        args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
