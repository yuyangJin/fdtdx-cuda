#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/scripts/load_env.sh"
PY="${CONDA_PREFIX}/bin/python"
BIN="${ROOT}/build/fdtd_step_kernel"
BASE="/home/jinyuyang/PACMAN_PROJECT/thuscc/HOLO/profiling"
STEPS="${HOLO_STEPS:-82}"
I="${HOLO_TRACE_I:-17}"
J="${HOLO_TRACE_J:-25}"
K="${HOLO_TRACE_K:-355}"
if (( STEPS < 1 )); then
  echo "HOLO_STEPS must be positive" >&2
  exit 2
fi
DATA="${ROOT}/tests/data/original_scan_terms"
mkdir -p "${DATA}"

FDTD_REFERENCE_PLATFORM=cuda HOLO_STEPS="${STEPS}" \
  HOLO_TRACE_I="${I}" HOLO_TRACE_J="${J}" HOLO_TRACE_K="${K}" \
  HOLO_TERMS_OUTPUT="${DATA}/reference.bin" \
  "${PY}" "${ROOT}/tests/generate_fdtdx_original_scan_terms.py"

"${BIN}" "${BASE}/fdtd_M_full_case.bin" "${DATA}/state_before.bin" "$((STEPS - 1))" >/dev/null
"${PY}" "${ROOT}/tests/compare_local_terms.py" \
  "${BASE}/fdtd_M_full_case.bin" "${DATA}/state_before.bin" \
  "${DATA}/reference.bin" "${I}" "${J}" "${K}"
