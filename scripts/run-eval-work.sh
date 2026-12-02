#!/usr/bin/env bash
# Zero-shot evaluation of a frozen work/ library module (no LLM in the loop).
set -euo pipefail
umask 077
export PATH="$HOME/.local/bin:$PATH"
out="$HOME/laundry-work/results/eval-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$out"
actor_dir=$(mktemp -d /var/tmp/laundry-eval-XXXXXXXX)
id laundryactor >/dev/null 2>&1 || sudo useradd --create-home --shell /bin/bash laundryactor
tar -xf prior-work.tar -C "$actor_dir"
bash scripts/prepare-actor.sh "$actor_dir/workspace" "$actor_dir/prior-work"
(cd "$actor_dir/prior-work" && find . -path './.git' -prune -o -type f -print | sort | xargs -r sha256sum) > "$out/prior-work.sha256"
rm -rf "$actor_dir/prior-work"
export UV_PYTHON_INSTALL_DIR="$actor_dir/python" UV_LINK_MODE=copy
uv python install 3.11
uv venv --python "$(uv python find --managed-python 3.11)" "$actor_dir/venv"
uv pip install --python "$actor_dir/venv/bin/python" numpy pillow
sudo chown -R laundryactor:laundryactor "$actor_dir"
pose=()
if [[ ${LAUNDRY_POSE:-seed} != seed ]]; then
  read -r -a pose <<< "--pose $LAUNDRY_POSE"
fi
episodes="${LAUNDRY_EPISODES:-1}"
budget="${LAUNDRY_BUDGET:-600}"
module="${LAUNDRY_EVAL_MODULE:?missing LAUNDRY_EVAL_MODULE}"
uv run --locked python -m laundry_robot.bridge \
  --garment "${LAUNDRY_GARMENT:-Pant_Short_Seen_0}" --kind "${LAUNDRY_KIND:-pant_short}" \
  --seed 0 --budget "$budget" --episodes "$episodes" --max-attempts-per-start 1 \
  ${pose[@]+"${pose[@]}"} --frames "$out/frames" --log "$out/episode.jsonl" \
  > "$out/bridge.log" 2>&1 &
bridge=$!
sim=""
cleanup() {
  if [[ -n "$sim" ]]; then kill "$sim" 2>/dev/null || true; fi
  kill "$bridge" 2>/dev/null || true
  sudo cp -a "$actor_dir/eval-summary.json" "$out/" 2>/dev/null || true
  sudo cp -a "$actor_dir/workspace/scratch" "$out/scratch" 2>/dev/null || true
  sudo chown -R "$(id -u):$(id -g)" "$out"
}
trap cleanup EXIT
for i in {1..90}; do
  [[ -s "$out/episode.jsonl.sim-url" ]] && break
  sleep 1
done
sim_url=$(cat "$out/episode.jsonl.sim-url")
(
  child=""
  trap 'if [[ -n "$child" ]]; then kill "$child" 2>/dev/null || true; fi' TERM INT
  rc=0
  bash scripts/run-agent-sim.sh "$out/episode.jsonl.sim-url" > "$out/sim.log" 2>&1 &
  child=$!
  wait "$child" || rc=$?
  python3 -c 'import json, sys; from urllib.request import Request, urlopen; urlopen(Request(sys.argv[1] + "/sim_exited", json.dumps({"reason": "simulator_exited" if sys.argv[2] == "0" else f"simulator_exited_{sys.argv[2]}"}).encode(), {"Content-Type": "application/json"}), timeout=5)' "$sim_url" "$rc" 2>/dev/null || true
) &
sim=$!

cat > "$actor_dir/run_eval_loop.py" <<'PYTHON'
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.getcwd())
from laundry_robot import Robot

module = os.environ["LAUNDRY_EVAL_MODULE"]
episodes = int(os.environ["LAUNDRY_EPISODES"])
summary_path = Path(os.environ["EVAL_SUMMARY"])
r = Robot()
results = []

for ep in range(episodes):
    t0 = time.time()
    if ep > 0:
        obs = r.reset()
        if obs.get("done"):
            results.append({"episode": ep, "error": f"reset failed: {obs.get('reason')}"})
            break
    else:
        obs = r.observe()
        if obs.get("done"):
            results.append({"episode": ep, "error": f"start failed: {obs.get('reason')}"})
            break
    start_idx = obs.get("start_index")
    proc = subprocess.run(
        [sys.executable, "-m", module],
        capture_output=True, text=True, timeout=300,
    )
    after = r.observe()
    done = bool(after.get("done"))
    reason = after.get("reason") if done else "not_folded"
    steps = after.get("targets_issued") if done else after.get("step")
    rec = {
        "episode": ep,
        "start_index": start_idx,
        "returncode": proc.returncode,
        "done": done,
        "reason": reason,
        "steps": steps,
        "elapsed_s": round(time.time() - t0, 1),
        "stdout": proc.stdout[-2000:],
        "stderr": proc.stderr[-2000:],
    }
    results.append(rec)
    print(f"Episode {ep} (start {start_idx}): reason={reason} steps={steps} rc={proc.returncode} ({rec['elapsed_s']}s)", flush=True)
    if proc.stdout.strip():
        print("  stdout:", proc.stdout.strip().splitlines()[-1], flush=True)
    if proc.returncode != 0 and proc.stderr.strip():
        print("  stderr:", proc.stderr.strip().splitlines()[-1], flush=True)
    summary_path.write_text(json.dumps({"module": module, "episodes": results}, indent=2))

folds = sum(1 for x in results if x.get("reason") == "success")
print(f"Zero-shot eval complete: {folds}/{len(results)} folded", flush=True)
PYTHON
sudo chown laundryactor:laundryactor "$actor_dir/run_eval_loop.py"
sudo -u laundryactor -H env -i -C "$actor_dir/workspace" \
  LAUNDRY_EVAL_MODULE="$module" LAUNDRY_EPISODES="$episodes" \
  EVAL_SUMMARY="$actor_dir/eval-summary.json" OPENBLAS_NUM_THREADS=1 \
  HOME=/home/laundryactor USER=laundryactor PATH="$actor_dir/venv/bin:/usr/bin:/bin" \
  "$actor_dir/venv/bin/python" "$actor_dir/run_eval_loop.py"
