#!/usr/bin/env bash
# Invoke only on an already prepared simulator host.
set -euo pipefail
cd "${LAUNDRY_WORKDIR:-$HOME/laundry-work}/lehome_solution/lehome-challenge"
expected=5ea947ed83abf414180f4c503dbb31b9d6aa39f8
if [[ $(git rev-parse HEAD) != "$expected" ]]; then
  echo "Simulator revision differs from the verified remote protocol ($expected)." >&2
  exit 1
fi
export LEHOME_DISABLE_KEYBOARD=1 LEHOME_NO_DEPTH=1
exec .venv/bin/python -u -m scripts.eval --policy_type remote \
  --remote_url "${LAUNDRY_URL:-http://127.0.0.1:8765}" \
  --garment_type top_long --garment_name Top_Long_Seen_0 \
  --num_episodes 1 --max_steps "${LAUNDRY_BUDGET:-300}" --seed 0 --same_seed \
  --headless --enable_cameras --device cpu
