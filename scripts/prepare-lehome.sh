#!/usr/bin/env bash
set -euo pipefail
base="${LAUNDRY_WORKDIR:-$HOME/laundry-work}"
repo="$base/lehome_solution"
pin=ca73828d82b61ad6cf60a0069f67892359a902d7
# Written only after the simulator install finishes, so a repeat launch on the
# same VM skips it and an interrupted install runs again.
installed="$base/.simulator-installed-$pin"
mkdir -p "$base"
if [[ ! -f "$installed" ]]; then
  if [[ ! -d "$repo/.git" ]]; then
    git clone https://github.com/IliaLarchenko/lehome_solution "$repo"
    git -C "$repo" checkout --detach "$pin"
  fi
  cd "$repo"
  git submodule update --init --recursive
  git rev-parse HEAD > "$base/solution-revision.txt"
  git submodule status --recursive > "$base/submodule-revisions.txt"
  # Keep the simulation assets. The upstream --no-data flag skips garment meshes too.
  bash setup.sh --no-tests
  touch "$installed"
else
  echo "Simulator already installed at $pin; skipping setup."
fi
if [[ ${LAUNDRY_SIM_ONLY:-0} == 1 ]]; then
  exit 0
fi
cd "$repo"
export PATH="$HOME/.local/bin:$PATH"
if [[ ! -s "$base/model-revision.txt" ]]; then
  revision=$(uv run python -c 'from huggingface_hub import model_info; print(model_info("IliaLarchenko/lehome_sim").sha)')
  printf '%s\n' "$revision" > "$base/model-revision.txt"
fi
uv run hf download IliaLarchenko/lehome_sim --revision "$(cat "$base/model-revision.txt")" \
  --local-dir outputs/checkpoints/lehome_sim
