#!/usr/bin/env bash
# Zero-shot multi-garment evaluation of a frozen work/ library module (no LLM).
set -euo pipefail
umask 077
export PATH="$HOME/.local/bin:$PATH"
results_root="${LAUNDRY_RESULTS_ROOT:-$HOME/laundry-work/results}"
out="$results_root/suite-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$out"
# Keep evaluator home (including eval-suite.json and logs) unreadable to laundryactor.
chmod 700 "$HOME"
actor_dir=$(mktemp -d /var/tmp/laundry-suite-XXXXXXXX)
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
for rule in "-d 169.254.169.254 -j REJECT" "-o lo -p tcp ! --dport 8765 -j REJECT"; do
  sudo iptables -C OUTPUT -m owner --uid-owner laundryactor $rule 2>/dev/null ||
    sudo iptables -I OUTPUT -m owner --uid-owner laundryactor $rule
done
cleanup() {
  sudo cp -a "$actor_dir/workspace/scratch" "$out/scratch" 2>/dev/null || true
  sudo chown -R "$(id -u):$(id -g)" "$out" 2>/dev/null || true
}
trap cleanup EXIT
uv run --locked python -m foldkit.eval_suite \
  --suite eval-suite.json \
  --module "${LAUNDRY_EVAL_MODULE:?missing LAUNDRY_EVAL_MODULE}" \
  --workspace "$actor_dir/workspace" \
  --actor-python "$actor_dir/venv/bin/python" \
  --actor-user laundryactor \
  --port 8765 \
  --budget "${LAUNDRY_BUDGET:-600}" \
  --output "$out"
