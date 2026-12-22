#!/usr/bin/env bash
# A fresh process for each run. All final states are written to node-local storage.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
[[ ${SLURM_JOB_PARTITION:-} == octave ]]
nvidia-smi --query-gpu=name,uuid --format=csv,noheader | grep A100
echo "job=$SLURM_JOB_ID"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export FDTD_REF_DIR="$tmp" FDTD_POL=x
unset FDTD_BEGIN FDTD_END
for size in s m; do
  export FDTD_SIZE=$size
  echo "size=$size upstream"
  time python -u tests/original_m.py
  cmp "$tmp/upstream_$size.bin" "tests/data/upstream_$size.bin"
  for round in 1 2 3; do
    echo "size=$size cuda=$round"
    time build/fdtd_step_kernel "--pillar-$size" "$tmp/state" x
    cat "$tmp/state" "$tmp/state.phasor" | cmp - "$tmp/upstream_$size.bin"
    rm "$tmp/state" "$tmp/state.phasor"
  done
  echo "size=$size state_and_phasor_bitwise_equal=true"
done
