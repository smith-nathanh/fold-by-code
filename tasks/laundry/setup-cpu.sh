#!/bin/sh
# Run from the fold-by-code root. Leave the LeHome environment untouched.
set -eu
venv=${1:-results/laundry-cpu}
revision=64911417bcb9b3fcd5105087c52ba47da4ac3733
archive=59b76676ed8aaa637c783f99ce550ec6110078d0f0c16737f029d8e7dd7eea90
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

uv venv --python 3.11 "$venv"
python="$venv/bin/python"
set --
if [ "$(uname -s)" = Linux ]; then set -- --torch-backend=cpu; fi
uv pip install --python "$python" newton==1.8.0 warp-lang==1.19.0 \
    numpy==2.4.6 pillow==13.0.0 torch==2.15.0 "$@"

# The NeDO implementation and weights are on a specific newton-neural branch.
curl -fsSL "https://codeload.github.com/newton-physics/newton-neural/tar.gz/$revision" -o "$work/nedo.tar.gz"
"$python" - "$work/nedo.tar.gz" "$archive" <<'PY'
import hashlib
import sys
with open(sys.argv[1], "rb") as source:
    if hashlib.file_digest(source, "sha256").hexdigest() != sys.argv[2]:
        sys.exit("newton-neural source checksum mismatch")
PY
tar -xzf "$work/nedo.tar.gz" -C "$work"
# Only the cloth solvers are used. The wider simulator extras are unnecessary.
uv pip install --python "$python" --no-deps "$work/newton-neural-$revision"
