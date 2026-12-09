"""Keep lightweight practice diagnostics when temporary workspaces are removed."""
import os
from pathlib import Path
import shutil
from tempfile import mkdtemp


LOG_SUFFIXES = (".log", ".txt")
MAX_LOG_BYTES = 256 * 1024
MAX_LOGS_TOTAL_BYTES = 2 * 1024 * 1024


def copy_scratch_logs(scratch: Path, dest: Path) -> list[str]:
    """Copy small text logs out of scratch/, keeping their relative paths."""
    copied, total = [], 0
    if scratch.is_symlink() or not scratch.is_dir():
        return copied
    for dirpath, dirnames, filenames in os.walk(scratch, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if not (Path(dirpath) / d).is_symlink())
        for name in sorted(filenames):
            src = Path(dirpath) / name
            if src.suffix not in LOG_SUFFIXES or src.is_symlink() or not src.is_file():
                continue
            size = src.stat().st_size
            if size == 0 or size > MAX_LOG_BYTES or total + size > MAX_LOGS_TOTAL_BYTES:
                continue
            rel = src.relative_to(scratch)
            target = dest / rel
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, target)
            except OSError:
                continue  # an unreadable log must not stop the hand-over
            total += size
            copied.append(rel.as_posix())
    return copied


def save_trial_logs(workspace: Path, episode: int, commit: str, stdout: str, stderr: str) -> Path:
    """Archive the policy's output beside its temporary checkout in real scratch/."""
    dest = Path(mkdtemp(dir=workspace.parent, prefix=f"trial-{episode}-{commit[:8]}-"))
    copy_scratch_logs(workspace / "scratch", dest / "scratch")
    for name, output in (("stdout.log", stdout), ("stderr.log", stderr)):
        if output:
            data = output.encode("utf-8", errors="replace")
            if len(data) > MAX_LOG_BYTES:
                marker = b"\n[output truncated]\n"
                end = (MAX_LOG_BYTES - len(marker)) // 2
                data = data[:end] + marker + data[-end:]
            (dest / name).write_text(data.decode("utf-8", errors="ignore"), encoding="utf-8")
    return dest
