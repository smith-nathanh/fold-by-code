#!/usr/bin/env bash
# Create a fresh terminal workspace. Pass a previous work directory to enable reuse.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: $0 NEW_WORKSPACE [PRIOR_WORK_DIRECTORY]" >&2
  exit 2
fi
root=$(cd "$(dirname "$0")/.." && pwd)
dest=$1
if [[ $# -eq 2 && ! -d $2 ]]; then
  echo "Prior work directory does not exist: $2" >&2
  exit 1
fi
mkdir "$dest"
mkdir "$dest/foldkit" "$dest/work" "$dest/scratch"
cp "$root"/{TASK.md,pyproject.toml,uv.lock,.python-version} "$dest/"
cp "$root"/foldkit/{__init__.py,budget.py,client.py,control_identity.py,coverage.py,experience.py,kinematics.py,logs.py,png.py,revisions.py,scene.py,so101_chain.json} "$dest/foldkit/"
if [[ $# -eq 2 ]]; then
  cp -R "$2/." "$dest/work/"
fi
# Keep work/ as a git repository so successive sessions can inspect history,
# diff their edits, and safely refactor or remove superseded code.
if command -v git >/dev/null 2>&1; then
  if [[ ! -d "$dest/work/.git" ]]; then
    git -C "$dest/work" init -q
  fi
  git -C "$dest/work" config user.name "laundry-agent"
  git -C "$dest/work" config user.email "laundry-agent@local"
  if [[ ! -f "$dest/work/.gitignore" ]]; then
    printf '__pycache__/\n*.pyc\n' > "$dest/work/.gitignore"
  fi
  git -C "$dest/work" add -A
  if ! git -C "$dest/work" diff --cached --quiet; then
    msg="Initialize work repository"
    if [[ $# -eq 2 ]]; then msg="Snapshot inherited work"; fi
    git -C "$dest/work" commit -q -m "$msg"
  fi
fi
