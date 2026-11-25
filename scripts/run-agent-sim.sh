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
# Read the task before Isaac constructs its garment RNG. The extra loop iteration
# lets the bridge record the observation after the last permitted action.
exec .venv/bin/python - "${LAUNDRY_URL:-http://127.0.0.1:8765}" <<'PYTHON'
import json
import os
import sys
from urllib.request import Request, urlopen

url = sys.argv[1].rstrip("/")
req = Request(url + "/launch_config", b"{}", {"Content-Type": "application/json"})
with urlopen(req, timeout=10) as response:
    cfg = json.load(response)
os.execv(sys.executable, [
    sys.executable, "-u", "-m", "scripts.eval", "--policy_type", "remote",
    "--remote_url", url, "--garment_type", cfg["garment_type"],
    "--garment_name", cfg["garment_name"], "--seed", str(cfg["seed"]),
    "--same_seed", "--num_episodes", "1", "--max_steps", str(cfg["budget"] + 1),
    "--headless", "--enable_cameras", "--device", "cpu",
])
PYTHON
