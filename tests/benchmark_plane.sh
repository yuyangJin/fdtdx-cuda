#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
[[ ${SLURM_JOB_PARTITION:-} == octave ]]
nvidia-smi --query-gpu=name --format=csv,noheader | grep A100
echo "job=$SLURM_JOB_ID"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
ref=tests/data/upstream_m.bin
det=${HOLO_ROOT:-../HOLO}/profiling/fdtd_M_full_detector.bin
for mode in file compact compact file file compact; do
  args=(tests/data/direct_source_16784.bin)
  if [[ $mode == compact ]]; then
    args=(x --gaussian-plane 437 5e-9 633e-9 0.2 0.874773204)
  fi
  echo "source=$mode"
  time build/fdtd_step_kernel tests/data/direct_cpml.bin "$tmp/state" 16784 \
    "${args[@]}" "$det" --plane-detector --detector-clock 9.532874347655028e-18 2.97575306e15 --material-first
  cat "$tmp/state" "$tmp/state.phasor" | cmp - "$ref"
done
