#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/scripts/load_env.sh"
if [[ "${SLURM_JOB_PARTITION:-}" != "octave" ]]; then
  echo "run_full_source_state_precision: submit this test in octave" >&2
  exit 2
fi
gpu_name="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)"
if [[ "${gpu_name}" != *A100* ]]; then
  echo "run_full_source_state_precision: expected A100, got ${gpu_name}" >&2
  exit 2
fi

PY="${CONDA_PREFIX}/bin/python"
BIN="${ROOT}/build/fdtd_step_kernel"
BASE="/home/jinyuyang/PACMAN_PROJECT/thuscc/HOLO/profiling"
PROFILE="${FDTD_REFERENCE_PROFILE:-${BASE}/fdtd_M_profile_gpu.npz}"
STEPS="${HOLO_STEPS:-1024}"
if [[ ! -f "${PROFILE}" ]]; then
  echo "run_full_source_state_precision: missing profile ${PROFILE}" >&2
  exit 2
fi

tmp="$(mktemp -d "${TMPDIR:-/tmp}/fdtdx-full-state.XXXXXX")"
trap 'rm -rf "${tmp}"' EXIT

FDTD_REFERENCE_PLATFORM=cuda "${PY}" "${ROOT}/tests/generate_original_fdtdx_case.py" \
  --input "${BASE}/fdtd_M_full_case.bin" \
  --source "${BASE}/fdtd_M_full_source.bin" \
  --profile "${PROFILE}" --steps "${STEPS}" \
  --output "${tmp}/roundtrip.bin" --expected "${tmp}/reference.bin"

"${BIN}" "${BASE}/fdtd_M_full_case.bin" "${tmp}/cuda.bin" "${STEPS}" \
  "${BASE}/fdtd_M_full_source.bin" >/dev/null
"${PY}" "${ROOT}/tests/compare_state.py" "${tmp}/reference.bin" "${tmp}/cuda.bin"
echo "full_source_state_precision_passed=true steps=${STEPS} profile=${PROFILE}"
