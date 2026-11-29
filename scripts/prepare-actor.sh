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
mkdir "$dest/laundry_robot" "$dest/work"
cp "$root"/{TASK.md,pyproject.toml,uv.lock,.python-version} "$dest/"
cp "$root"/laundry_robot/{__init__.py,client.py,kinematics.py,png.py,scene.py,so101_chain.json} "$dest/laundry_robot/"
if [[ $# -eq 2 ]]; then
  cp -R "$2/." "$dest/work/"
fi
