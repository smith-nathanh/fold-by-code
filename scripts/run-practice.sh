#!/usr/bin/env bash
# Run on the prepared simulator VM. SkyPilot injects one process-scoped secret.
set -euo pipefail
set +x
: "${RHO_AGENT_API_KEY:?missing OpenAI credential}"
key=$RHO_AGENT_API_KEY
unset RHO_AGENT_API_KEY OPENAI_API_KEY RHO_AGENT_BASE_URL
umask 077
export PATH="$HOME/.local/bin:$PATH"
root=$PWD
out="$HOME/laundry-work/results/practice-001"
mkdir "$out"
actor_dir=$(mktemp -d /var/tmp/laundry-practice-XXXXXXXX)
printf '%s\n' "$actor_dir" > "$out/actor-location"
id laundryactor >/dev/null 2>&1 || sudo useradd --create-home --shell /bin/bash laundryactor
if ! command -v bwrap >/dev/null; then
  sudo apt-get update -qq
  sudo apt-get install -y bubblewrap
fi
bash scripts/prepare-actor.sh "$actor_dir/workspace"
cp scripts/practice-agent.py "$actor_dir/workspace/run_trial.py"
# Install the harness from a local source archive of the user's checked commit.
tar -xf rho-source.tar -C "$actor_dir"
export UV_PYTHON_INSTALL_DIR="$actor_dir/python" UV_LINK_MODE=copy
uv python install 3.11
uv venv --python "$(uv python find --managed-python 3.11)" "$actor_dir/venv"
uv pip install --python "$actor_dir/venv/bin/python" "$actor_dir/rho-src" numpy pillow
sudo chown -R laundryactor:laundryactor "$actor_dir"
uv run --locked python -m laundry_robot.bridge --garment Top_Long_Seen_0 --seed 0 --budget 3000 --log "$out/episode.jsonl" > "$out/bridge.log" 2>&1 &
bridge=$!
sim=""
cleanup() {
  if [[ -n "$sim" ]]; then kill "$sim" 2>/dev/null || true; fi
  kill "$bridge" 2>/dev/null || true
  sudo cp -a "$actor_dir/workspace/work" "$out/work" 2>/dev/null || true
  for f in sessions agent-result.json; do
    if sudo test -e "$actor_dir/$f"; then sudo cp -a "$actor_dir/$f" "$out/"; fi
  done
  sudo chown -R "$(id -u):$(id -g)" "$out"
}
trap cleanup EXIT
for i in {1..90}; do
  [[ -s "$out/episode.jsonl.sim-url" ]] && break
  sleep 1
done
bash scripts/run-agent-sim.sh "$out/episode.jsonl.sim-url" > "$out/sim.log" 2>&1 &
sim=$!
cd "$actor_dir/workspace"
# Use the actor's own uid; no cloud keys or evaluator paths in its environment.
printf '%s\n' "$key" | timeout 72m sudo -u laundryactor -H env -i HOME=/home/laundryactor USER=laundryactor PATH="$actor_dir/venv/bin:/usr/bin:/bin" "$actor_dir/venv/bin/python" run_trial.py
