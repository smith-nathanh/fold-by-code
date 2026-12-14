#!/usr/bin/env bash
# Run only the tools on the simulator VM. The Mac owns the Codex process and its login.
set -euo pipefail
actor_dir=$1
out=$2
project=$3
control=$(dirname "$out")
seconds=${LAUNDRY_LOCAL_SECONDS:-8520}
workspace="$actor_dir/workspace"
python="$actor_dir/venv/bin/python"
actor=(sudo -n -u laundryactor -H env -i -C "$workspace" HOME=/home/laundryactor
       USER=laundryactor PATH="$actor_dir/venv/bin:/usr/local/bin:/usr/bin:/bin")
sandbox=(bwrap --die-with-parent --ro-bind / / --bind "$workspace" "$workspace"
         --bind /home/laundryactor /home/laundryactor --tmpfs /tmp --unshare-pid --proc /proc --dev /dev)
"${actor[@]}" "$python" - "$seconds" "$out" "$project" <<'PY'
import json, sys, time
from pathlib import Path
from foldkit.harnesses import run_preflight
run_preflight(Path.cwd(), sys.argv[2:], harness="codex-local", store_dir=Path.cwd().parent/"sessions")
Path("session.json").write_text(json.dumps(dict(phase="practice", deadline_unix=time.time()+int(sys.argv[1]))))
PY
# The SSH account owns this file. The model can only send JSON to the unprivileged worker.
{
  printf 'set -eu\n'
  printf 'test ! -f %q\n' "$control/finish"
  printf 'exec '
  printf '%q ' "${actor[@]}" "${sandbox[@]}" "$python" -I "$workspace/local_tools.py" worker
  printf '\n'
} > "$control/command.tmp"
mv "$control/command.tmp" "$control/actor-command"
trap 'rm -f -- "$control/actor-command"' EXIT
start=$SECONDS
reason=completed
while [[ ! -e "$control/finish" ]]; do
  if (( SECONDS - start > seconds + 120 )); then reason=timeout; break; fi
  if [[ -e "$control/pulse" ]]; then
    if (( $(date +%s) - $(stat -c %Y "$control/pulse") > 120 )); then reason=disconnected; break; fi
  elif (( SECONDS - start > 180 )); then
    reason=unattached
    break
  fi
  sleep 2
done
rm -f -- "$control/actor-command"
printf '%s\n' "$reason" > "$out/local-status"
"${actor[@]}" "${sandbox[@]}" "$python" - <<'PY' > "$out/finalize-result.json"
import json, time
from pathlib import Path
from foldkit.client import Robot
from foldkit.finalize import finalize
try:
    history = Robot().history()
except Exception:
    history = None
print(json.dumps(finalize(Path.cwd(), history, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))))
PY
