#!/bin/sh
# From fold-by-code with the pinned laundry CPU environment and YAM assets.
set -eu
export CUDA_VISIBLE_DEVICES=""
py=results/laundry-cpu/bin/python
root=${1:-results/sheets}
ref=${2:-results/yam-extraction-v1-practice-000/trajectory.npz}
workers=${WORKERS:-2}
pkg=tasks.laundry.fidelity
for mode in sheets sheets-refined 2 2-light 4 4-light; do
    "$py" -m "$pkg.sheets" "$root" nedo-layers "$mode" --workers "$workers"
done
"$py" -m "$pkg.sheets" "$root" nedo-pad sheets --workers "$workers"
for mode in sheets 2 4; do
    "$py" -m "$pkg.sheets" "$root" style3d "$mode" --workers "$workers"
done
"$py" -m "$pkg.layer_gate" "$root" "$root/report"
"$py" -m "$pkg.station" "$ref" "$root/recorded" nedo-layers 64 --physics-hz 2000 --gates "$root"
"$py" -m "$pkg.station" "$ref" "$root/replanned" nedo-layers 64 --physics-hz 2000 --gates "$root" \
   --replan-after "$root/recorded"
"$py" -m "$pkg.pair" "$ref" "$root"
