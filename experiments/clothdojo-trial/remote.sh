#!/usr/bin/env bash
# Runs on the trial VM. Two matched flattening runs: as shipped, then with
# ClothDojo's cloth-to-gripper springs switched off. No credentials needed.
set -euo pipefail
REV=ba4cf0b87eec09e4fe49a8f65042a48e9c3f92c8
RUN_LIMIT=25m
cd "$HOME"
exec > >(tee -a trial.log) 2>&1
status() { echo "$1" > "$HOME/status"; echo "== $1 $(date -u +%H:%M:%S)"; }
finish() {
  code=$?
  [ $code = 0 ] && status DONE || status "FAILED($code)"
  # Leave time to copy results. launch.sh stops the VM sooner once it has them.
  sudo shutdown -h +20 || true
}
trap finish EXIT
sudo shutdown -c 2>/dev/null || true   # clear a shutdown left by an earlier failed attempt
status INSTALL
nvidia-smi
export PATH="$HOME/.local/bin:$PATH"
sudo apt-get update -qq
sudo apt-get install -y -qq python3-pip git git-lfs patch ffmpeg libgl1 libegl1 libglib2.0-0 >/dev/null
command -v uv >/dev/null || python3 -m pip install --user -q uv
if [ ! -d ClothDojo ]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone -q --filter=blob:none https://github.com/clothdojo/clothdojo.github.io.git ClothDojo
fi
cd ClothDojo
git checkout -q "$REV"
uv --version
uv python install 3.11
[ -x .venv/bin/python ] || uv venv --seed --python 3.11 .venv
status DOWNLOAD
fetch() {
  # Hugging Face allows 500 anonymous API calls per 5 minutes. Plain HTTP avoids
  # one call per file. Finished files are kept, so a retry only fetches the rest.
  for attempt in 1 2 3 4; do
    HF_HUB_DISABLE_XET=1 timeout 30m bash scripts/download.sh flatten && return 0
    echo "download attempt $attempt failed"; [ $attempt = 4 ] || sleep 310
  done
  return 1
}
fetch > "$HOME/download.log" 2>&1 &
download=$!
timeout 40m bash scripts/setup.sh
wait $download
source .venv/bin/activate
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 5 > "$HOME/gpu.csv" &
monitor=$!
# Keep the full state, so the audit can see attachment and velocities.
sed -i 's/"--storage-kind", "render_only_v1"/"--storage-kind", "full"/' src/clothdojo/quickstart.py
grep -q '"--storage-kind", "full"' src/clothdojo/quickstart.py
flag=src/clothdojo/sim/grasp.py
trial() {
  status "RUN $1"
  start=$SECONDS
  timeout --kill-after=60s $RUN_LIMIT clothdojo generate --output "outputs/$1"
  echo "$1 seconds $((SECONDS-start))"
  timeout --kill-after=60s 15m clothdojo replay "outputs/$1/rollout"
  python "$HOME/grip_audit.py" "outputs/$1/rollout" "$HOME/results/$1"
  mkdir -p "$HOME/results/$1"
  cp -r "outputs/$1/logs" "$HOME/results/$1/"
  for camera in review/videos/cam_high review-low/videos/cam_low; do
    cp "outputs/$1/rollout/$camera"/*.mp4 "$HOME/results/$1/$(basename $camera).mp4"
  done
}
mkdir -p "$HOME/results"
trial as-shipped
# The gripper never opens below -1, so the springs never engage. Finger friction stays.
sed -i 's/^ATTACH_OPENNESS_THRESHOLD = 0.1$/ATTACH_OPENNESS_THRESHOLD = -1.0/' $flag
grep -q '^ATTACH_OPENNESS_THRESHOLD = -1.0$' $flag
trial friction-only
git checkout -q -- $flag
kill $monitor
cp "$HOME/gpu.csv" "$HOME/trial.log" "$HOME/download.log" "$HOME/results/"
