#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
[[ ${SLURM_JOB_PARTITION:-} == octave ]]
nvidia-smi --query-gpu=name --format=csv,noheader | grep A100
echo "job=$SLURM_JOB_ID"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export FDTD_REF_DIR="$tmp" FDTD_POL=x FDTD_SIZE=xl
echo "upstream including setup, compilation and output"
time python -u tests/original_m.py
for i in 1 2 3; do
  echo "standalone CUDA including setup and output $i"
  time build/fdtd_step_kernel --pillar-xl "$tmp/state" x
  cat "$tmp/state" "$tmp/state.phasor" | cmp - "$tmp/upstream_xl.bin"
  rm "$tmp/state" "$tmp/state.phasor"
done
echo xl_bitwise_passed
