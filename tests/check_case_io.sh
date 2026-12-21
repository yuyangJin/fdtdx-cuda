#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CXX="${CXX:-g++}"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/fdtdx_case_io.XXXXXX")"
trap 'rm -rf "${TMP}"' EXIT
"${CXX}" -O2 -std=c++17 -I"${ROOT}/include" \
  "${ROOT}/tests/case_io_smoke.cpp" "${ROOT}/src/host/case_io.cpp" \
  -o "${TMP}/case_io_smoke"
"${CXX}" -O2 -std=c++17 -I"${ROOT}/include" \
  "${ROOT}/tests/aux_io_smoke.cpp" "${ROOT}/src/host/case_io.cpp" \
  -o "${TMP}/aux_io_smoke"
"${TMP}/case_io_smoke" \
  "${ROOT}/tests/data/random_17x13x23_s16_case.bin" "${TMP}/state.bin" "${TMP}/case.bin"
"${CONDA_PREFIX:-/usr}/bin/python3" - "${ROOT}/tests/data/random_17x13x23_s16_case.bin" "${TMP}/state.bin" <<'PY'
import struct
import sys
from pathlib import Path
case = Path(sys.argv[1]).read_bytes()
state = Path(sys.argv[2]).read_bytes()
nx, ny, nz = struct.unpack_from('3i', case)
cells = nx * ny * nz
expected = 12 + (3 + 3 + 6 + 6) * cells * 4
if len(state) != expected or state != case[:expected]:
    raise SystemExit('case_io output does not match state prefix')
print(f'case_io_smoke_passed=true bytes={len(state)}')
PY
cmp "${ROOT}/tests/data/random_17x13x23_s16_case.bin" "${TMP}/case.bin"
echo "case_writer_byte_equal=true"
"${TMP}/aux_io_smoke" "${TMP}/source.bin" "${TMP}/detector.bin"
