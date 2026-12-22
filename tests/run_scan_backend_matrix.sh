#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/scripts/load_env.sh"

if [[ "${SLURM_JOB_PARTITION:-}" != "octave" ]]; then
  echo "run_scan_backend_matrix: submit this diagnostic in octave" >&2
  exit 2
fi
gpu_name="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)"
if [[ "${gpu_name}" != *A100* ]]; then
  echo "run_scan_backend_matrix: expected A100, got ${gpu_name}" >&2
  exit 2
fi

PY="${CONDA_PREFIX}/bin/python"
BIN="${ROOT}/build/fdtd_step_kernel"
BASE="/home/jinyuyang/PACMAN_PROJECT/thuscc/HOLO/profiling"
STEPS="${HOLO_STEPS:-128}"
I="${HOLO_TRACE_I:-17}"
J="${HOLO_TRACE_J:-25}"
K="${HOLO_TRACE_K:-355}"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/fdtdx-scan-matrix.XXXXXX")"
trap 'rm -rf "${tmp}"' EXIT

for platform in cpu cuda; do
  FDTD_REFERENCE_PLATFORM="${platform}" \
    HOLO_STEPS="${STEPS}" HOLO_TRACE_I="${I}" HOLO_TRACE_J="${J}" HOLO_TRACE_K="${K}" \
    HOLO_TRACE_OUTPUT="${tmp}/reference_${platform}.bin" \
    "${PY}" "${ROOT}/tests/generate_fdtdx_original_scan_trace.py"
done

"${BIN}" "${BASE}/fdtd_M_full_case.bin" "${tmp}/cuda_state.bin" "${STEPS}" \
  --trace-cell "${I}" "${J}" "${K}" --trace-output "${tmp}/cuda_trace.bin" >/dev/null

"${PY}" "${ROOT}/tests/compare_scan_backends.py" \
  --cuda "${tmp}/cuda_trace.bin" \
  --cpu "${tmp}/reference_cpu.bin" \
  --gpu "${tmp}/reference_cuda.bin"
