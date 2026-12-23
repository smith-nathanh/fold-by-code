#!/usr/bin/env bash
# ClothDojo trial on one GCP L4. Nothing is created without "launch --approved".
#   trial.sh plan | launch --approved | status | collect | stop | delete
set -euo pipefail
NAME=clothdojo-trial
PROJECT=fincolqwen
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/../../results/clothdojo-trial"
ZONES="us-central1-a us-central1-b us-central1-c us-east1-b us-east1-c us-east1-d us-east4-a us-east4-c us-west1-a us-west1-b us-west1-c"
ZONES="$ZONES asia-east1-a asia-east1-b asia-east1-c asia-south1-a asia-south1-b asia-south1-c europe-west1-b europe-west1-c europe-west2-a europe-west2-b europe-west3-a europe-west3-b europe-west4-a europe-west4-b europe-west4-c northamerica-northeast1-b northamerica-northeast1-c northamerica-northeast2-a northamerica-northeast2-b"
SEARCH_SECONDS=21600   # keep looking for an L4 this long, one sweep every 10 minutes
create=(gcloud compute instances create "$NAME" --project "$PROJECT"
  --machine-type g2-standard-12 --maintenance-policy TERMINATE
  --image-family common-cu129-ubuntu-2204-nvidia-580 --image-project deeplearning-platform-release
  --boot-disk-size 120GB --boot-disk-type pd-balanced
  --no-service-account --no-scopes            # third-party code gets no Google access
  --max-run-duration 3h --instance-termination-action STOP  # enforced by Google
  --metadata install-nvidia-driver=True)
g() { gcloud compute "$@" --project "$PROJECT"; }
zone() {
  local z
  z=$(g instances list --filter="name=$NAME" --format="value(zone.basename())")
  [ -n "$z" ] || { echo "No $NAME VM exists." >&2; exit 1; }
  echo "$z"
}
case "${1:-plan}" in
  plan)
    echo "Would try these zones in order, stopping at the first with an L4: $ZONES"
    printf '%q ' "${create[@]}"; echo "--zone ZONE" ;;
  launch)
    [ "${2:-}" = --approved ] || { echo "Refusing: needs Nate's approval, then 'launch --approved'." >&2; exit 2; }
    [ -z "$(g instances list --filter="name=$NAME" --format="value(name)")" ] || { echo "$NAME already exists." >&2; exit 1; }
    log=$(mktemp)
    z=
    deadline=$((SECONDS+SEARCH_SECONDS))
    while [ -z "$z" ] && [ $SECONDS -lt $deadline ]; do
    echo "Sweep $(date +%H:%M:%S)"
    for candidate in $ZONES; do
      [ $SECONDS -lt $deadline ] || break
      echo "Trying $candidate"
      if "${create[@]}" --zone "$candidate" 2>&1 | tee "$log"; then z=$candidate; break; fi
      # Only a stockout moves on. Any other error stops here.
      grep -qE "ZONE_RESOURCE_POOL_EXHAUSTED|does not have enough resources" "$log" || exit 1
    done
    [ -n "$z" ] || sleep 600
    done
    [ -n "$z" ] || { echo "No L4 available. Nothing was created."; exit 1; }
    ready=
    for _ in $(seq 60); do
      if g ssh "$NAME" --zone "$z" --quiet --ssh-flag="-o ConnectTimeout=10" --command "nvidia-smi -L" 2>/dev/null; then ready=1; break; fi
      sleep 10
    done
    if [ -z "$ready" ]; then
      echo "VM or GPU driver not ready in time. Stopping it."
      g instances stop "$NAME" --zone "$z" --quiet
      exit 1
    fi
    g scp "$HERE/remote.sh" "$HERE/grip_audit.py" "$NAME:" --zone "$z" --quiet
    g ssh "$NAME" --zone "$z" --quiet --command "nohup bash remote.sh >/dev/null 2>&1 </dev/null & sleep 1; echo started" ;;
  status)
    z=$(zone)
    g instances describe "$NAME" --zone "$z" --format="value(status)"
    g ssh "$NAME" --zone "$z" --quiet --command "cat status; tail -5 trial.log" ;;
  collect)
    z=$(zone); mkdir -p "$OUT"
    g scp --recurse "$NAME:results/*" "$NAME:trial.log" "$OUT/" --zone "$z" --quiet ;;
  stop) g instances stop "$NAME" --zone "$(zone)" --quiet ;;
  delete) g instances delete "$NAME" --zone "$(zone)" ;;
  *) sed -n 2,3p "$0"; exit 2 ;;
esac
