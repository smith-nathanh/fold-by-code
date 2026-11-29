"""Turn a fetched run's saved overhead frames into one video per episode.

Usage: python scripts/make-replay.py results/<run>/practice-<time>
Needs ffmpeg. Frames are every fifth step of a 90 Hz simulation, so 18 frames
a second plays at the simulation's own speed.
"""
from pathlib import Path
import subprocess
import sys


def main(run):
    episodes = sorted((Path(run) / "frames").glob("episode-*"))
    if not episodes:
        raise SystemExit(f"no saved frames under {run}/frames")
    for folder in episodes:
        video = Path(run) / f"replay-{folder.name}.mp4"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "18",
                        "-pattern_type", "glob", "-i", str(folder / "*.png"),
                        "-pix_fmt", "yuv420p", "-crf", "20", str(video)], check=True)
        print(video, f"({len(list(folder.glob('*.png')))} frames)")


if __name__ == "__main__":
    main(sys.argv[1])
