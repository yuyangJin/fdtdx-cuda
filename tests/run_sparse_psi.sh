#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
[[ ${SLURM_JOB_PARTITION:-} == octave ]]
nvidia-smi --query-gpu=name --format=csv,noheader | grep A100
echo "job=$SLURM_JOB_ID"
base=${FDTD_M_PREFIX:-../HOLO/profiling/fdtd_M_full}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
bin=build/fdtd_step_kernel
for mode in sparse dense dense sparse; do
  opts=(--z-profile --record-detector)
  if [[ $mode == dense ]]; then opts+=(--dense-psi); fi
  time "$bin" "${base}_case.bin" "$tmp/$mode" 16784 "${base}_source.bin" \
      "${base}_detector.bin" "${opts[@]}" 2>"$tmp/log"
  cat "$tmp/log"
  grep -q "psi_storage=${mode}_updates" "$tmp/log"
  if [[ -f "$tmp/sparse" && -f "$tmp/dense" ]]; then
    cmp "$tmp/sparse" "$tmp/dense"
    cmp "$tmp/sparse.phasor" "$tmp/dense.phasor"
  fi
done
echo dense_sparse_equal=true
status=0
python tests/compare_state.py "${base}_expected.bin" "$tmp/sparse" || status=1
cmp "$tmp/sparse.phasor" <(tail -c 16 "${base}_expected.bin") || status=1
exit "$status"
