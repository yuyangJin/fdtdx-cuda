#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
[[ ${SLURM_JOB_PARTITION:-} == octave ]]
nvidia-smi --query-gpu=name --format=csv,noheader | grep A100
echo "job=$SLURM_JOB_ID"
root=$PWD
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp build/fdtd_step_kernel "$tmp/"
cd "$tmp"
run_native() {
  echo "native size=${3:-m} pol=$1"
  time PATH=/usr/bin:/bin ./fdtd_step_kernel --pillar-"${3:-m}" state "$1" ${4:+"$4"}
  cat state state.phasor | cmp - "$root/tests/data/$2"
  echo "state_and_phasor_bitwise_equal=true"
  rm state state.phasor
}
run_file() {
  echo "file pol=x"
  time ./fdtd_step_kernel "$root/tests/data/direct_cpml.bin" state 16784 \
    x --gaussian-plane 437 5e-9 633e-9 0.2 0.874773204 \
    "$root/../HOLO/profiling/fdtd_M_full_detector.bin" --plane-detector \
    --detector-clock 9.532874347655028e-18 2.97575306e15 --material-first
  cat state state.phasor | cmp - "$root/tests/data/upstream_m.bin"
  rm state state.phasor
}
if [[ ${1:-} == --buffers ]]; then
  for size in s m; do
    for mode in --double-buffer --in-place --in-place --double-buffer --double-buffer --in-place; do
      run_native x "upstream_${size}.bin" "$size" "$mode"
    done
  done
  exit 0
fi
if [[ ${1:-} == --xl ]]; then
  run_native x upstream_xl.bin xl
  run_native y upstream_xl_y.bin xl
  exit 0
fi
if [[ ${1:-} == --both ]]; then
  run_native x upstream_s.bin s
  run_native y upstream_s_y.bin s
fi
run_native y upstream_m_y.bin
run_native x upstream_m.bin
if [[ ${1:-} == --benchmark ]]; then
  run_file
  run_file
  run_native x upstream_m.bin
  run_native x upstream_m.bin
  run_file
fi
