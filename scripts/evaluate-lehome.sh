#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
cd "${LAUNDRY_WORKDIR:-$HOME/laundry-work}/lehome_solution"
uv run python scripts/run_eval.py \
  --checkpoint_dir outputs/checkpoints/lehome_sim \
  --config_name pi_modified_bc_rl \
  --garment_types top_long \
  --num_workers 1 --num_episodes 1 --no_wandb
