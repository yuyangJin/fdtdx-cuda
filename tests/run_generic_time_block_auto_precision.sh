#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/scripts/load_env.sh"
if [[ "${SLURM_JOB_PARTITION:-}" != "octave" ]]; then
  echo "run_generic_time_block_auto_precision: submit this test in octave" >&2
  exit 2
fi
if ! nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | grep -q A100; then
  echo "run_generic_time_block_auto_precision: expected A100" >&2
  exit 2
fi

if [[ -n "${FDTD_CUDA_BIN:-}" ]]; then
  BIN="${FDTD_CUDA_BIN}"
elif [[ -x "${ROOT}/build-a100/fdtd_step_kernel" ]]; then
  BIN="${ROOT}/build-a100/fdtd_step_kernel"
else
  BIN="${ROOT}/build/fdtd_step_kernel"
fi
MEDIUM_CASE="${FDTD_AUTO_MEDIUM_CASE:-${ROOT}/build/case156_medium_zero.bin}"
LARGE_CASE="${FDTD_AUTO_LARGE_CASE:-/home/jinyuyang/PACMAN_PROJECT/thuscc/HOLO/profiling/fdtd_M_full_case.bin}"
LARGE_SOURCE="${FDTD_AUTO_LARGE_SOURCE:-/home/jinyuyang/PACMAN_PROJECT/thuscc/HOLO/profiling/fdtd_M_orig128_source.bin}"
STEPS="${FDTD_AUTO_STEPS:-128}"
WORK="${ROOT}/build/generic-time-block-auto-test.$$"
mkdir -p "${WORK}"
trap 'rm -rf "${WORK}"' EXIT

run_case() {
  local name="$1" case_file="$2" expected="$3"
  shift 3
  local extra=("$@")
  [[ -f "${case_file}" ]] || { echo "missing case ${case_file}" >&2; exit 2; }
  "${BIN}" "${case_file}" "${WORK}/${name}-default.bin" "${STEPS}" "${extra[@]}" \
    2>"${WORK}/${name}-default.log"
  "${BIN}" "${case_file}" "${WORK}/${name}-auto.bin" "${STEPS}" "${extra[@]}" \
    --generic-time-block auto 2>"${WORK}/${name}-auto.log"
  cmp "${WORK}/${name}-default.bin" "${WORK}/${name}-auto.bin"
  grep -q "generic_time_block=auto ${expected}" "${WORK}/${name}-auto.log"
  echo "generic_time_block_auto_${name}_passed=true steps=${STEPS} selection=${expected}"
}

# nz=100 is deliberately below the runtime threshold.  It must preserve the
# ordinary kernel and produce exactly the same state.
run_case medium "${MEDIUM_CASE}" "fallback reason=runtime_conditions"

# The M case satisfies the runtime-verified large-grid conditions and must use
# width=64/depth=40 while retaining bitwise state equality with the baseline.
run_case large "${LARGE_CASE}" "selected width=64 depth=40"

# A dense initial psi state must keep the dense reference kernel.
run_case large_dense "${LARGE_CASE}" "fallback reason=runtime_conditions" --dense-psi

if [[ -f "${LARGE_SOURCE}" ]]; then
  run_case large_uniform_source "${LARGE_CASE}" "selected width=64 depth=40" "${LARGE_SOURCE}"
fi
