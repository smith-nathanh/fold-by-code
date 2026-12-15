#!/usr/bin/env bash
# Run on the prepared simulator VM. SkyPilot injects one process-scoped secret.
set -euo pipefail
set +x
if [[ ${LAUNDRY_HARNESS:-} == codex-local ]]; then
  key=""
else
  key=${RHO_AGENT_API_KEY:?missing model API credential}
fi
unset RHO_AGENT_API_KEY OPENAI_API_KEY ANTHROPIC_API_KEY GEMINI_API_KEY CODEX_API_KEY RHO_AGENT_BASE_URL RHO_AGENT_API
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
cp foldkit/harnesses.py foldkit/finalize.py "$actor_dir/workspace/foldkit/"
if [[ ${LAUNDRY_PRACTICE_POOL:-0} == 1 && ${LAUNDRY_EVAL_AGENT:-0} != 1 ]]; then
  cp foldkit/variants.py "$actor_dir/workspace/foldkit/"
fi
if [[ ${LAUNDRY_HAS_DEV_REPORT:-0} == 1 && -f dev-report.md ]]; then
  cp dev-report.md "$actor_dir/workspace/DEV_REPORT.md"
fi
if [[ ${LAUNDRY_HAS_DEV_OUTPUT:-0} == 1 && -f dev-output.md ]]; then
  cp dev-output.md "$actor_dir/workspace/DEV_OUTPUT.md"
fi
unset LAUNDRY_PRIOR_EXPERIENCE
if [[ ${LAUNDRY_HAS_EXPERIENCE:-0} == 1 ]]; then
  LAUNDRY_PRIOR_EXPERIENCE=$(mktemp -d "$HOME/train-archive-XXXXXXXX")
  export LAUNDRY_PRIOR_EXPERIENCE
  tar -xf experience.tar -C "$LAUNDRY_PRIOR_EXPERIENCE"
fi
if [[ ${LAUNDRY_HAS_DEV_FRAMES:-0} == 1 ]]; then
  mkdir "$actor_dir/workspace/DEV_FRAMES"
  tar -xf dev-frames.tar -C "$actor_dir/workspace/DEV_FRAMES"
fi
# Install actor Python environment and selected coding-agent harness.
harness="${LAUNDRY_HARNESS:-rho-agent}"
export UV_PYTHON_INSTALL_DIR="$actor_dir/python" UV_LINK_MODE=copy
uv python install 3.11
uv venv --python "$(uv python find --managed-python 3.11)" "$actor_dir/venv"
if [[ "$harness" == rho-agent ]]; then
  if [[ -n ${LAUNDRY_RHO_SPEC:-} ]]; then
    uv pip install --python "$actor_dir/venv/bin/python" "$LAUNDRY_RHO_SPEC" numpy pillow
  elif [[ -f rho-source.tar ]]; then
    tar -xf rho-source.tar -C "$actor_dir"
    uv pip install --python "$actor_dir/venv/bin/python" "$actor_dir/rho-src[anthropic]" numpy pillow
  else
    echo "Neither LAUNDRY_RHO_SPEC nor rho-source.tar was provided" >&2
    exit 1
  fi
else
  uv pip install --python "$actor_dir/venv/bin/python" numpy pillow
  ensure_node20() {
    local major=0
    if PATH=/usr/local/bin:/usr/bin:/bin command -v node >/dev/null 2>&1; then
      major=$(PATH=/usr/local/bin:/usr/bin:/bin node -v 2>/dev/null | sed -E 's/^v([0-9]+).*/\1/' || echo 0)
    fi
    if (( major < 20 )); then
      (
        umask 022
        curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -H DEBIAN_FRONTEND=noninteractive bash -
        sudo -H DEBIAN_FRONTEND=noninteractive apt-get install -y nodejs
      )
    fi
  }
  install_global_cli() {
    local bin_name=$1 pkg_name=$2
    if ! sudo -u laundryactor env -i PATH=/usr/local/bin:/usr/bin:/bin bash -c "command -v $bin_name >/dev/null 2>&1"; then
      ensure_node20
      (
        umask 022
        sudo -H npm install -g "$pkg_name"
        sudo chmod -R a+rX /usr/lib/node_modules /usr/local/lib/node_modules 2>/dev/null || true
      )
    fi
  }
  if [[ "$harness" == claude-code ]]; then
    install_global_cli claude @anthropic-ai/claude-code
  elif [[ "$harness" == codex ]]; then
    install_global_cli codex @openai/codex
  elif [[ "$harness" == gemini-cli ]]; then
    install_global_cli gemini @google/gemini-cli
  fi
fi
if [[ "$harness" == codex-local ]]; then
  cp foldkit/local_tools.py "$actor_dir/workspace/"
fi
sudo chown -R laundryactor:laundryactor "$actor_dir"
# Record inherited --prior-work control files (if any) so clean rollbacks to
# the inherited library always pass verified-code enforcement.
uv run --locked python -m foldkit.work_guard baseline \
  --work-dir "$actor_dir/workspace/work" \
  --read-as-user laundryactor \
  --store-dir "$out/verified-work" >/dev/null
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
if [[ ${LAUNDRY_TRAIN_VARIATION:-off} != off ]]; then
  if [[ $starts != practice_pool || ${LAUNDRY_EVAL_AGENT:-0} == 1 ]]; then
    echo "Train variation requires a practice pool and is disabled for evaluation" >&2
    exit 2
  fi
  pool+=(--train-variation "$LAUNDRY_TRAIN_VARIATION")
fi
# Practice shows the actor the scorer's per-condition checks; the single-episode
# held-out agent evaluation does not.
checks=()
if [[ ${LAUNDRY_EVAL_AGENT:-0} != 1 ]]; then
  checks=(--expose-checks)
  # submit-practice.py --demos stages the organizers' demonstrations for the pool.
  if [[ ${LAUNDRY_HAS_DEMOS:-0} == 1 && $starts == practice_pool && -f demos.json ]]; then
    checks+=(--demos demos.json)
  fi
fi
uv run --locked python -m foldkit.bridge --garment "${LAUNDRY_GARMENT:-Top_Long_Seen_0}" --kind "${LAUNDRY_KIND:-top_long}" --seed 0 --budget "${LAUNDRY_BUDGET:-1500}" --episodes "${LAUNDRY_EPISODES:-4}" --max-attempts-per-start "${LAUNDRY_MAX_ATTEMPTS_PER_START:-3}" ${pool[@]+"${pool[@]}"} ${pose[@]+"${pose[@]}"} ${seeds[@]+"${seeds[@]}"} ${checks[@]+"${checks[@]}"} --frames "$out/frames" --frame-every 2 --encode-video --work-dir "$actor_dir/workspace/work" --work-user laundryactor --verified-snapshots "$out/verified-work" --log "$out/episode.jsonl" > "$out/bridge.log" 2>&1 &
bridge=$!
sim=""
cleanup() {
  if [[ -n "$sim" ]]; then
    kill "$sim" 2>/dev/null || true
    wait "$sim" 2>/dev/null || true
  fi
  kill "$bridge" 2>/dev/null || true
  wait "$bridge" 2>/dev/null || true
  if [[ -n ${LAUNDRY_PRIOR_EXPERIENCE:-} ]]; then
    rm -rf -- "$LAUNDRY_PRIOR_EXPERIENCE"
  fi
  sudo cp -a "$actor_dir/workspace/work" "$out/work" 2>/dev/null || true
  for f in sessions agent-result.json finalize-result.json consolidation-result.json; do
    if sudo test -e "$actor_dir/$f"; then sudo cp -a "$actor_dir/$f" "$out/"; fi
  done
  sudo chown -R "$(id -u):$(id -g)" "$out"
  if [[ -d "$out/work" && -d "$out/verified-work" ]]; then
    uv run --locked python -m foldkit.work_guard enforce \
      --work-dir "$out/work" \
      --store-dir "$out/verified-work" \
      --report "$out/work-guard.json" || true
    # The guard may have put back older control code; make the hand-over
    # result describe the library that will be scored.
    uv run --locked python -m foldkit.finalize \
      --work "$out/work" --result "$out/finalize-result.json" \
      --guard "$out/work-guard.json" || true
  fi
}
trap cleanup EXIT
for i in {1..90}; do
  [[ -s "$out/episode.jsonl.sim-url" ]] && break
  sleep 1
done
uv run --locked python -m foldkit.sim_supervisor \
  --sim-url-file "$out/episode.jsonl.sim-url" \
  --log "$out/sim.log" &
sim=$!
if [[ "$harness" == codex-local ]]; then
  timeout -k 30 165m bash scripts/local-actor.sh "$actor_dir" "$out" "$root"
  exit 0
fi
# Use the actor's own uid; no cloud keys in its environment. Only that uid can
# enter the workspace. The two paths are ones the trial must find unreadable.
printf '%s\n' "$key" | sudo -u laundryactor -H env -i -C "$actor_dir/workspace" LAUNDRY_HARNESS="$harness" LAUNDRY_HARNESS_CMD="${LAUNDRY_HARNESS_CMD:-}" LAUNDRY_MODEL="${LAUNDRY_MODEL:-gpt-6.2-sol}" LAUNDRY_MAX_COST="${LAUNDRY_MAX_COST:-8}" LAUNDRY_STARTS="$starts" LAUNDRY_REASONING_EFFORT="${LAUNDRY_REASONING_EFFORT:-medium}" LAUNDRY_CONSOLIDATE="${LAUNDRY_CONSOLIDATE:-0}" LAUNDRY_EVAL_AGENT="${LAUNDRY_EVAL_AGENT:-0}" HOME=/home/laundryactor USER=laundryactor PATH="$actor_dir/venv/bin:/usr/local/bin:/usr/bin:/bin" timeout -k 30 165m "$actor_dir/venv/bin/python" run_trial.py "$out" "$root"
