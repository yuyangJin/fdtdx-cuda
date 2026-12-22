#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
[[ $SLURM_JOB_PARTITION == octave ]]
echo job="$SLURM_JOB_ID"
nvidia-smi --query-gpu=name --format=csv,noheader | grep A100
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for width in 0 16 16 0 0 16; do
  echo width="$width"
  args=()
  if ((width)); then args+=(--slab "$width"); fi
  time build/fdtd_step_kernel --pillar-m "$tmp/state" x "${args[@]}"
  cat "$tmp/state" "$tmp/state.phasor" | cmp - tests/data/upstream_m.bin
done
for width in 1 7 40; do
  build/fdtd_step_kernel --pillar-s "$tmp/state" y --slab "$width"
  cat "$tmp/state" "$tmp/state.phasor" | cmp - tests/data/upstream_s_y.bin
done
echo x_slabs_passed
