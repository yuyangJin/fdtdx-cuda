#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/scripts/load_env.sh"
if [[ "${SLURM_JOB_PARTITION:-}" != "octave" ]]; then
  echo "run_generic_time_block_precision: submit this test in octave" >&2
  exit 2
fi
if ! nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | grep -q A100; then
  echo "run_generic_time_block_precision: expected A100" >&2
  exit 2
fi

BASE="/home/jinyuyang/PACMAN_PROJECT/thuscc/HOLO/profiling"
if [[ -n "${FDTD_CUDA_BIN:-}" ]]; then
  BIN="${FDTD_CUDA_BIN}"
elif [[ -x "${ROOT}/build-a100/fdtd_step_kernel" ]]; then
  BIN="${ROOT}/build-a100/fdtd_step_kernel"
else
  BIN="${ROOT}/build/fdtd_step_kernel"
fi
PY="${CONDA_PREFIX}/bin/python"
STEPS="${GENERIC_TIME_BLOCK_STEPS:-16}"
TMP_ROOT="${FDTD_TMPDIR:-${ROOT}/build/tmp}"
mkdir -p "${TMP_ROOT}"
export TMPDIR="${TMP_ROOT}"
tmp="$(mktemp -d "${TMP_ROOT}/fdtdx-generic-time-block.XXXXXX")"
trap 'rm -rf "${tmp}"' EXIT

FDTD_REFERENCE_PLATFORM=cuda "${PY}" "${ROOT}/tests/generate_original_fdtdx_case.py" \
  --input "${BASE}/fdtd_M_full_case.bin" \
  --profile "${BASE}/fdtd_M_profile_gpu.npz" --steps "${STEPS}" \
  --output "${tmp}/roundtrip.bin" --expected "${tmp}/reference.bin"

"${BIN}" "${BASE}/fdtd_M_full_case.bin" "${tmp}/cuda.bin" "${STEPS}" \
  --generic-time-block 64 64 >/dev/null
"${PY}" "${ROOT}/tests/compare_state.py" \
  "${tmp}/reference.bin" "${tmp}/cuda.bin"
echo "generic_time_block_precision_passed=true steps=${STEPS} width=64 depth=64"
