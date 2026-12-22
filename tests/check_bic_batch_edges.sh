#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
[[ $SLURM_JOB_PARTITION == octave ]]
echo job="$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,uuid --format=csv,noheader | grep A100
exe=${FDTD_BUILD_DIR:-build}/fdtd_step_kernel
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for size in s m; do
  depth=32
  if [[ $size == m ]]; then depth=24; fi
  for count in "$((depth-1))" "$depth" "$((2*depth-1))" "$((2*depth))" "$((2*depth+1))" 4097; do
    args=("--bic-$size" "$tmp/state" y --tilt-deg -9.5 --steps "$count")
    "$exe" "${args[@]}" --scalar-spectrum
    mv "$tmp/state.phasor" "$tmp/ref"
    for mode in --block-graph --no-block-graph; do
      "$exe" "${args[@]}" "$mode"
      cmp "$tmp/state.phasor" "$tmp/ref"
      echo size="$size" count="$count" mode="$mode" phasor_match=true
    done
  done
done
