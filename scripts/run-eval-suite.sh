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
trap 'rm -rf -- "$actor_dir"' EXIT
id laundryactor >/dev/null 2>&1 || sudo useradd --create-home --shell /bin/bash laundryactor
command -v bwrap >/dev/null || { echo 'Evaluation requires bubblewrap' >&2; exit 1; }
tar -xf prior-work.tar -C "$actor_dir"
# Do not follow links, run Git hooks from the archive or carry Train logs and
# bytecode into the scoring environment. Keep a receipt for the original files.
if [[ -n $(find "$actor_dir/prior-work" ! -type d ! -type f -print -quit) ]]; then
  echo 'Evaluation work must contain only ordinary files and directories' >&2
  exit 1
fi
(cd "$actor_dir/prior-work" && find . -path './.git' -prune -o -type f -print0 | sort -z | xargs -0r sha256sum) > "$out/prior-work.sha256"
rm -rf -- "$actor_dir/prior-work/.git" "$actor_dir/prior-work/logs"
find "$actor_dir/prior-work" -name __pycache__ -type d -prune -exec rm -rf -- {} +
bash scripts/prepare-actor.sh "$actor_dir/workspace" "$actor_dir/prior-work"
rm -rf -- "$actor_dir/prior-work" "$actor_dir/workspace/work/.git"
export UV_PYTHON_INSTALL_DIR="$actor_dir/python" UV_LINK_MODE=copy
uv python install 3.11
uv venv --python "$(uv python find --managed-python 3.11)" "$actor_dir/venv"
uv pip install --python "$actor_dir/venv/bin/python" numpy pillow
# The evaluator owns the frozen workspace and runtime. Every invocation gets
# separate scratch, home and temporary mounts in foldkit.eval_suite.
sudo chgrp -R laundryactor "$actor_dir"
chmod -R g+rX,go-w "$actor_dir"
for rule in "-d 169.254.169.254 -j REJECT" "-o lo -p tcp ! --dport 8765 -j REJECT"; do
  sudo iptables -C OUTPUT -m owner --uid-owner laundryactor $rule 2>/dev/null ||
    sudo iptables -I OUTPUT -m owner --uid-owner laundryactor $rule
done
uv run --locked python -m foldkit.eval_suite \
  --suite eval-suite.json \
  --module "${LAUNDRY_EVAL_MODULE:?missing LAUNDRY_EVAL_MODULE}" \
  --workspace "$actor_dir/workspace" \
  --actor-python "$actor_dir/venv/bin/python" \
  --actor-user laundryactor \
  --port 8765 \
  --budget "${LAUNDRY_BUDGET:-600}" \
  --output "$out"
