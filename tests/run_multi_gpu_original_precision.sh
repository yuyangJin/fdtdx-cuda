#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/scripts/load_env.sh"
if [[ "${SLURM_JOB_PARTITION:-}" != "octave" ]]; then
  echo "run_multi_gpu_original_precision: submit this test in octave" >&2
  exit 2
fi
gpu_name="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)"
if [[ "${gpu_name}" != *A100* ]]; then
  echo "run_multi_gpu_original_precision: expected A100, got ${gpu_name}" >&2
  exit 2
fi

CASE="${1:-/home/jinyuyang/PACMAN_PROJECT/thuscc/HOLO/profiling/fdtd_M_full_case.bin}"
SOURCE="${2:-/home/jinyuyang/PACMAN_PROJECT/thuscc/HOLO/profiling/fdtd_M_full_source.bin}"
PROFILE="${FDTD_REFERENCE_PROFILE:-/home/jinyuyang/PACMAN_PROJECT/thuscc/HOLO/profiling/fdtd_M_profile_gpu.npz}"
PY="${CONDA_PREFIX}/bin/python"
BIN="${ROOT}/build/fdtd_multi_gpu"
if [[ ! -x "${BIN}" ]]; then
  echo "missing ${BIN}. Run make first." >&2
  exit 1
fi

# Keep the default matrix short enough for routine regression while covering
# both early source propagation and a longer source sequence. Callers can use
# MULTI_GPU_STEPS="2 128 1024 16784" for the full M sequence.
read -r -a STEPS_LIST <<< "${MULTI_GPU_STEPS:-2 128 1024}"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/fdtdx-multi-original.XXXXXX")"
trap 'rm -rf "${tmp}"' EXIT

for steps in "${STEPS_LIST[@]}"; do
  reference="${tmp}/reference_${steps}.bin"
  cuda_state="${tmp}/cuda_${steps}.bin"
  FDTD_REFERENCE_PLATFORM=cuda "${PY}" "${ROOT}/tests/generate_original_fdtdx_case.py" \
    --input "${CASE}" --source "${SOURCE}" --profile "${PROFILE}" \
    --steps "${steps}" --output "${tmp}/roundtrip_${steps}.bin" \
    --expected "${reference}"
  "${BIN}" "${CASE}" "${cuda_state}" "${steps}" "${SOURCE}" >/dev/null
  "${PY}" "${ROOT}/tests/compare_state.py" "${reference}" "${cuda_state}"
  echo "multi_gpu_original_fdtdx_precision_passed=true steps=${steps}"
done
