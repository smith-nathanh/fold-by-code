#!/bin/sh
# From fold-by-code after setup-cpu.sh
set -eu
uv pip install --python results/laundry-cpu/bin/python mujoco==4.2.0
base=https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/b0655057a9df2abe39ea7fc989914ba6f248301c/i2rt_yam
dir=results/yam-4310
mkdir -p "$dir/assets"
for file in yam_linear_4310.xml LICENSE README.md; do
    curl -fsSL --retry 2 "$base/$file" -o "$dir/$file"
done
mkdir -p "$dir/assets/linear_4310"
for file in model2.stl $(seq 2 11 | sed 's/.*/model2__&.stl/') linear_4310/gripper.stl linear_4310/tip_left.stl linear_4310/tip_right.stl linear_4310/d405_wrist_linear_4310.stl; do
    curl -fsSL --retry 2 "$base/assets/$file" -o "$dir/assets/$file"
done
