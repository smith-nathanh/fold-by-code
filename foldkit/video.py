"""Encode saved overhead episode PNGs into compact, smooth MP4 clips."""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile


def _escape_concat_path(path: Path) -> str:
    return str(path).replace("'", "'\\''")


def encode_episode_frames(
    frame_dir: Path,
    output_mp4: Path | None = None,
    *,
    frame_every: int = 2,
    hold_seconds: float = 1.5,
    remove_pngs: bool = True,
    timeout: float = 120.0,
) -> Path | None:
    """Convert ``frame_dir/*.png`` to an H.264 MP4 and optionally delete raw PNGs.

    Returns the output MP4 path if encoding succeeded, or ``None`` if no frames
    exist or ``ffmpeg`` is unavailable (leaving PNGs untouched in that case).
    Raises RuntimeError if ``ffmpeg`` is present but every codec attempt fails.
    """
    frame_dir = Path(frame_dir).resolve()
    if not frame_dir.is_dir():
        return None
    imgs = sorted(frame_dir.glob("*.png"))
    if not imgs:
        return None
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None

    out = Path(output_mp4).resolve() if output_mp4 is not None else frame_dir.with_suffix(".mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    fps = max(4.0, round(30.0 / max(1, frame_every), 1))
    dt = 1.0 / fps

    lines = [f"file '{_escape_concat_path(p)}'\nduration {dt:.4f}\n" for p in imgs[:-1]]
    last_escaped = _escape_concat_path(imgs[-1])
    lines.append(f"file '{last_escaped}'\nduration {hold_seconds:.4f}\n")
    lines.append(f"file '{last_escaped}'\n")

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as fh:
        fh.write("".join(lines))
        concat_file = Path(fh.name)
    tmp_out = out.with_suffix(".tmp.mp4")
    last_err = ""
    try:
        vf = "pad=ceil(iw/2)*2:ceil(ih/2)*2,fps=24,format=yuv420p"
        for vcodec_args in (
            ["-c:v", "libx264", "-crf", "23", "-preset", "veryfast"],
            ["-c:v", "mpeg4", "-q:v", "5"],
        ):
            proc = subprocess.run(
                [
                    ffmpeg, "-y", "-loglevel", "error",
                    "-f", "concat", "-safe", "0", "-i", str(concat_file),
                    "-vf", vf,
                    *vcodec_args,
                    "-movflags", "+faststart",
                    str(tmp_out),
                ],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if proc.returncode == 0 and tmp_out.is_file() and tmp_out.stat().st_size > 0:
                tmp_out.replace(out)
                if remove_pngs:
                    shutil.rmtree(frame_dir, ignore_errors=True)
                return out
            last_err = (proc.stderr or "").strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"ffmpeg failed to encode {frame_dir}: {last_err}")
    finally:
        concat_file.unlink(missing_ok=True)
        tmp_out.unlink(missing_ok=True)
