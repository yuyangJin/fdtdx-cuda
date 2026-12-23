#!/usr/bin/env bash
set -euo pipefail

# Run inside an allocation with two GPUs. The case deliberately starts with
# nonzero E, H, psi_E and psi_H so that sparse zero-state assumptions cannot
# hide a missing CPML recurrence.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/scripts/load_env.sh"
PY="${CONDA_PREFIX}/bin/python"
BIN="${ROOT}/build/fdtd_multi_gpu"
REF="${ROOT}/build/fdtd_step_kernel"
if [[ ! -x "${BIN}" || ! -x "${REF}" ]]; then
  echo "build/fdtd_multi_gpu and build/fdtd_step_kernel are required" >&2
  exit 1
fi

tmp="$(mktemp -d "${TMPDIR:-/tmp}/fdtdx-nonzero-psi.XXXXXX")"
trap 'rm -rf "${tmp}"' EXIT
case_file="${tmp}/case.bin"
multi_file="${tmp}/multi.bin"
single_file="${tmp}/single.bin"
"${PY}" "${ROOT}/tests/generate_multi_size_case.py" "${case_file}" 11 9 15 --seed 123
FDTD_BATCH_DEPTH="${FDTD_BATCH_DEPTH:-1}" "${BIN}" "${case_file}" "${multi_file}" 4 >/dev/null
"${REF}" "${case_file}" "${single_file}" 4 --dense-psi >/dev/null
"${PY}" "${ROOT}/tests/compare_state.py" "${single_file}" "${multi_file}"
echo "multi_gpu_nonzero_psi_precision_passed=true"
