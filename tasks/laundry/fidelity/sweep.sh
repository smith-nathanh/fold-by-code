#!/bin/sh
# From fold-by-code, with the pinned CPU environment installed.
set -eu
export CUDA_VISIBLE_DEVICES=""
py=results/laundry-cpu/bin/python
root=${1:-results/fidelity}
workers=${WORKERS:-2}
measure_suite() {
    label=$1
    shift
    "$py" -m tasks.laundry.fidelity.suite "$root/$label" --workers "$workers" "$@"
}
measure_suite matrix --matrix
measure_suite fine-load --fine-load
for count in 32 64; do
    for mm in 20 10; do
        measure_suite "plate-$count-$mm" --backend nedo-area --iterations "$count" --mesh-mm "$mm" --hz 2000 --plate
    done
done
measure_suite squeeze --squeeze
measure_suite squeeze1k --squeeze --hz 1000
measure_suite squeeze2k --squeeze --hz 2000
measure_suite quadratic --backend nedo-quadratic --iterations 32
for count in 64 128; do
    measure_suite "low$count" --backend nedo --iterations "$count" --epsilon .0001 --contact-only
done
measure_suite anchored32 --backend nedo-anchored --iterations 32
measure_suite ramp --ramp
measure_suite area32 --backend nedo-area --iterations 32
measure_suite area10 --backend nedo-area --iterations 32 --mesh-mm 10
measure_suite area64 --backend nedo-area --iterations 64
measure_suite area-ramp --ramp --backend nedo-area
measure_suite hinge-matrix --hinge
measure_suite fine-fast --backend nedo-area --contact-only --mesh-mm 10 --hz 1000 --iterations 32
measure_suite fine64 --backend nedo-area --contact-only --mesh-mm 10 --iterations 64
measure_suite fine-fast64 --backend nedo-area --contact-only --mesh-mm 10 --hz 1000 --iterations 64
for mm in 20 10; do
    measure_suite "servo$mm" --backend nedo-area --mesh-mm "$mm" --iterations 32 --servo
    measure_suite "pair-$mm-servo" --backend nedo-area --mesh-mm "$mm" --iterations 64 --hz 1000 --servo
done
measure_suite pair-20-contact-only --backend nedo-area --iterations 64 --hz 1000 --contact-only
"$py" -m tasks.laundry.fidelity.report "$root/report" "$root/matrix" "$root/quadratic" \
    "$root/low64" "$root/low128" "$root/anchored32" "$root/ramp" "$root/area32" \
    "$root/area10" "$root/area64" "$root/area-ramp" "$root/hinge-matrix" \
    "$root/fine-fast" "$root/fine64" "$root/fine-fast64" "$root/servo20" "$root/servo10" \
    "$root/pair-20-servo" "$root/pair-10-servo" "$root/pair-20-contact-only" "$root/squeeze" "$root/squeeze1k" "$root/squeeze2k" "$root/fine-load" \
    "$root/plate-32-20" "$root/plate-32-10" "$root/plate-64-20" "$root/plate-64-10"
