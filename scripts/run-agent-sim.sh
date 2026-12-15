#!/usr/bin/env bash
# Invoke only on an already prepared simulator host.
set -euo pipefail
export LAUNDRY_OBSERVER_SCRIPT="$(cd "$(dirname "$0")" && pwd)/sim-observer.py"
cd "${LAUNDRY_WORKDIR:-$HOME/laundry-work}/lehome_solution/lehome-challenge"
expected=5ea947ed83abf414180f4c503dbb31b9d6aa39f8
if [[ $(git rev-parse HEAD) != "$expected" ]]; then
  echo "Simulator revision differs from the verified remote protocol ($expected)." >&2
  exit 1
fi
# The top camera renders depth, which the observer forwards to the bridge.
export LEHOME_DISABLE_KEYBOARD=1
# Only the bridge may request variation. Don't let ambient augmentation
# settings change an evaluation, a recorded placement, or a clean demo.
unset LEHOME_GARMENT_AUGMENTATION LEHOME_AUG_CONFIG
# Read the task before Isaac constructs its garment RNG. The extra loop iteration
# lets the bridge record the observation after the last permitted action.
exec .venv/bin/python - "${1:-}" <<'PYTHON'
import json
import os
import sys
from urllib.request import Request, urlopen

from pathlib import Path

url = Path(sys.argv[1]).read_text().strip() if sys.argv[1] else os.environ["LAUNDRY_SIM_URL"]
req = Request(url + "/launch_config", b"{}", {"Content-Type": "application/json"})
with urlopen(req, timeout=10) as response:
    cfg = json.load(response)
entry = [os.environ["LAUNDRY_OBSERVER_SCRIPT"]]
os.execv(sys.executable, [
    sys.executable, "-u", *entry, "--policy_type", "remote",
    "--remote_url", url, "--garment_type", cfg["garment_type"],
    "--garment_name", cfg["garment_name"], "--seed", str(cfg["seed"]),
    "--same_seed", "--num_episodes", "1", "--max_steps", str(cfg["budget"] + 1),
    "--headless", "--enable_cameras", "--device", "cpu",
    # Isaac's app aborts itself when its main loop stalls for 120 s. Ours stalls
    # by design while the actor thinks, so the hang detector is turned off.
    # Use --kit_args=... so argparse does not treat the leading "--" as a flag.
    "--kit_args=--/app/hangDetector/enabled=false",
])
PYTHON
