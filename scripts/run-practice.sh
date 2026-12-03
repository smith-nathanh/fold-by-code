#!/usr/bin/env bash
# Run on the prepared simulator VM. SkyPilot injects one process-scoped secret.
set -euo pipefail
set +x
: "${RHO_AGENT_API_KEY:?missing model API credential}"
key=$RHO_AGENT_API_KEY
unset RHO_AGENT_API_KEY OPENAI_API_KEY ANTHROPIC_API_KEY RHO_AGENT_BASE_URL RHO_AGENT_API
umask 077
export PATH="$HOME/.local/bin:$PATH"
root=$PWD
results_root="${LAUNDRY_RESULTS_ROOT:-$HOME/laundry-work/results}"
mkdir -p "$results_root"
out="$results_root/practice-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$out"
# The job's working copy names the garment and holds the evaluator's code and logs.
chmod 700 "$HOME"
actor_dir=$(mktemp -d /var/tmp/laundry-practice-XXXXXXXX)
printf '%s\n' "$actor_dir" > "$out/actor-location"
id laundryactor >/dev/null 2>&1 || sudo useradd --create-home --shell /bin/bash laundryactor
if ! command -v bwrap >/dev/null; then
  sudo apt-get update -qq
  sudo apt-get install -y bubblewrap
fi
# submit-practice.py --prior-work stages an earlier session's work/ archive here.
if [[ $(cat job-mode) == practice-prior-work ]]; then
  tar -xf prior-work.tar -C "$actor_dir"
  bash scripts/prepare-actor.sh "$actor_dir/workspace" "$actor_dir/prior-work"
  (cd "$actor_dir/prior-work" && find . -path './.git' -prune -o -type f -print | sort | xargs -r sha256sum) > "$out/prior-work.sha256"
  rm -rf "$actor_dir/prior-work"
else
  bash scripts/prepare-actor.sh "$actor_dir/workspace"
fi
cp scripts/practice-agent.py "$actor_dir/workspace/run_trial.py"
if [[ ${LAUNDRY_HAS_DEV_REPORT:-0} == 1 && -f dev-report.md ]]; then
  cp dev-report.md "$actor_dir/workspace/DEV_REPORT.md"
fi
# Install rho-agent from the pinned GitHub spec (or staged local archive if --rho-repo was used).
export UV_PYTHON_INSTALL_DIR="$actor_dir/python" UV_LINK_MODE=copy
uv python install 3.11
uv venv --python "$(uv python find --managed-python 3.11)" "$actor_dir/venv"
if [[ -n ${LAUNDRY_RHO_SPEC:-} ]]; then
  uv pip install --python "$actor_dir/venv/bin/python" "$LAUNDRY_RHO_SPEC" numpy pillow
elif [[ -f rho-source.tar ]]; then
  tar -xf rho-source.tar -C "$actor_dir"
  uv pip install --python "$actor_dir/venv/bin/python" "$actor_dir/rho-src[anthropic]" numpy pillow
else
  echo "Neither LAUNDRY_RHO_SPEC nor rho-source.tar was provided" >&2
  exit 1
fi
sudo chown -R laundryactor:laundryactor "$actor_dir"
# The actor needs the bridge and the model API. Keep it away from the cloud
# metadata service, which hands out this VM's credentials, and from every other
# local service, including the simulator's side of the bridge.
for rule in "-d 169.254.169.254 -j REJECT" "-o lo -p tcp ! --dport 8765 -j REJECT"; do
  sudo iptables -C OUTPUT -m owner --uid-owner laundryactor $rule 2>/dev/null ||
    sudo iptables -I OUTPUT -m owner --uid-owner laundryactor $rule
done
# submit-practice.py --train-split, --start-pose/--starts, or --seeds configures starts.
pose=()
seeds=()
pool=()
starts=same
if [[ ${LAUNDRY_PRACTICE_POOL:-0} == 1 && -f train-split.json ]]; then
  pool=(--practice-pool train-split.json --seed-base "${LAUNDRY_SEED_BASE:-100}")
  starts=practice_pool
elif [[ -n ${LAUNDRY_SEEDS:-} ]]; then
  read -r -a seeds <<< "--seeds $LAUNDRY_SEEDS"
  if (( ${#seeds[@]} > 2 )); then starts=varied; fi
elif [[ ${LAUNDRY_POSE:-seed} != seed ]]; then
  read -r -a pose <<< "--pose $LAUNDRY_POSE"
  if (( ${#pose[@]} > 7 )); then starts=varied; fi
fi
uv run --locked python -m foldkit.bridge --garment "${LAUNDRY_GARMENT:-Top_Long_Seen_0}" --kind "${LAUNDRY_KIND:-top_long}" --seed 0 --budget "${LAUNDRY_BUDGET:-1500}" --episodes "${LAUNDRY_EPISODES:-4}" --max-attempts-per-start "${LAUNDRY_MAX_ATTEMPTS_PER_START:-3}" ${pool[@]+"${pool[@]}"} ${pose[@]+"${pose[@]}"} ${seeds[@]+"${seeds[@]}"} --frames "$out/frames" --log "$out/episode.jsonl" > "$out/bridge.log" 2>&1 &
bridge=$!
sim=""
cleanup() {
  if [[ -n "$sim" ]]; then kill "$sim" 2>/dev/null || true; fi
  kill "$bridge" 2>/dev/null || true
  sudo cp -a "$actor_dir/workspace/work" "$out/work" 2>/dev/null || true
  for f in sessions agent-result.json consolidation-result.json; do
    if sudo test -e "$actor_dir/$f"; then sudo cp -a "$actor_dir/$f" "$out/"; fi
  done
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
  # Tell the bridge immediately if the simulator crashes or exits so the actor
  # is never left hanging with stale episodes_left.
  python3 -c 'import json, sys; from urllib.request import Request, urlopen; urlopen(Request(sys.argv[1] + "/sim_exited", json.dumps({"reason": "simulator_exited" if sys.argv[2] == "0" else f"simulator_exited_{sys.argv[2]}"}).encode(), {"Content-Type": "application/json"}), timeout=5)' "$sim_url" "$rc" 2>/dev/null || true
) &
sim=$!
# Use the actor's own uid; no cloud keys in its environment. Only that uid can
# enter the workspace. The two paths are ones the trial must find unreadable.
printf '%s\n' "$key" | sudo -u laundryactor -H env -i -C "$actor_dir/workspace" LAUNDRY_MODEL="${LAUNDRY_MODEL:-gpt-6.2-sol}" LAUNDRY_MAX_COST="${LAUNDRY_MAX_COST:-8}" LAUNDRY_STARTS="$starts" LAUNDRY_REASONING_EFFORT="${LAUNDRY_REASONING_EFFORT:-medium}" LAUNDRY_CONSOLIDATE="${LAUNDRY_CONSOLIDATE:-1}" LAUNDRY_EVAL_AGENT="${LAUNDRY_EVAL_AGENT:-0}" HOME=/home/laundryactor USER=laundryactor PATH="$actor_dir/venv/bin:/usr/bin:/bin" timeout -k 30 165m "$actor_dir/venv/bin/python" run_trial.py "$out" "$root"
