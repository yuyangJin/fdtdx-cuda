#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/scripts/load_env.sh"
if [[ "${SLURM_JOB_PARTITION:-}" != "octave" ]]; then
  echo "check_multi_gpu_psi_halo: submit this test in octave" >&2
  exit 2
fi

CASE="${1:-/home/jinyuyang/PACMAN_PROJECT/thuscc/HOLO/profiling/fdtd_M_full_case.bin}"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/fdtdx-psi-halo.XXXXXX")"
trap 'rm -rf "${TMP}"' EXIT

# The ordinary M split is in a CPML-free interior region. Its psi halo must be
# skipped, while a synthetic nonzero CPML plane at the split must re-enable the
# exchange. The synthetic case keeps all other arrays from the reference case.
python3 - "${CASE}" "${TMP}/boundary_cpml.bin" <<'PY'
import sys
import numpy as np

source, target = sys.argv[1:]
with open(source, "rb") as stream:
    shape = np.fromfile(stream, dtype=np.int32, count=3)
    nx, ny, nz = map(int, shape)
    n = nx * ny * nz
    arrays = [np.fromfile(stream, dtype=np.float32, count=count * n)
              for count in (3, 3, 6, 6, 6, 6, 6, 3, 3, 3, 3)]

a, b = arrays[4], arrays[5]
# Exercise the nonzero initialization path as well as the CPML exchange path.
arrays[0][0] = np.float32(1.0)
split = nz // 2
for component in range(6):
    base = component * n
    for plane_index in range(nx * ny):
        q = plane_index * nz + split
        a[base + q] = np.float32(0.125)
        b[base + q] = np.float32(0.875)

with open(target, "wb") as stream:
    shape.tofile(stream)
    for array in arrays:
        array.tofile(stream)
PY

run_and_compare() {
  local case_path="$1"
  local tag="$2"
  local expected_mode="$3"
  "${ROOT}/build/fdtd_multi_gpu" "${case_path}" "${TMP}/${tag}.multi.bin" 64 2>&1 |
    tee "${TMP}/${tag}.log"
  grep -q "psi_halo_exchange=${expected_mode}" "${TMP}/${tag}.log"
  "${ROOT}/build/fdtd_step_kernel" "${case_path}" "${TMP}/${tag}.single.bin" 64 >/dev/null
  "${CONDA_PREFIX}/bin/python" "${ROOT}/tests/compare_state.py" \
    "${TMP}/${tag}.single.bin" "${TMP}/${tag}.multi.bin"
}

"${ROOT}/build/fdtd_multi_gpu" "${CASE}" "${TMP}/ordinary.multi.bin" 64 2>&1 |
  tee "${TMP}/ordinary.log"
grep -q "initial_zero_states=E:true H:true psi_E:true psi_H:true" "${TMP}/ordinary.log"
grep -q "psi_halo_exchange=skipped" "${TMP}/ordinary.log"
"${ROOT}/build/fdtd_step_kernel" "${CASE}" "${TMP}/ordinary.single.bin" 64 >/dev/null
"${CONDA_PREFIX}/bin/python" "${ROOT}/tests/compare_state.py" \
  "${TMP}/ordinary.single.bin" "${TMP}/ordinary.multi.bin"
run_and_compare "${TMP}/boundary_cpml.bin" boundary enabled
grep -q "initial_zero_states=E:false" "${TMP}/boundary.log"
echo "multi_gpu_psi_halo_precision_passed=true"
