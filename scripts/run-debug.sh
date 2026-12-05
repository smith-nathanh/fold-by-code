#!/usr/bin/env bash
# A live diagnosis session on the prepared simulator VM: the bridge and the
# simulator run with no agent, and an operator drives the client through an SSH
# tunnel to port 8765. It ends after an hour without a command.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
results_root="${LAUNDRY_RESULTS_ROOT:-$HOME/laundry-work/results}"
out="$results_root/debug-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$out"
uv run --locked python -m foldkit.bridge --garment "${LAUNDRY_GARMENT:-Top_Long_Seen_0}" --kind "${LAUNDRY_KIND:-top_long}" --seed 0 --budget 900 --episodes 300 --timeout 3600 --choose-pose --expose-effort --frames "$out/frames" --frame-every 10 --log "$out/episode.jsonl" > "$out/bridge.log" 2>&1 &
bridge=$!
trap 'kill "$bridge" 2>/dev/null || true' EXIT
for i in {1..90}; do
  [[ -s "$out/episode.jsonl.sim-url" ]] && break
  sleep 1
done
echo "Debug session ready to start the simulator; results in $out"
bash scripts/run-agent-sim.sh "$out/episode.jsonl.sim-url" > "$out/sim.log" 2>&1 || { tail -45 "$out/sim.log" | sed -E 's@/sim/[A-Za-z0-9_-]+@/sim/REDACTED@g'; exit 1; }
echo "Debug session ended"
