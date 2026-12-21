#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CXX="${CXX:-g++}"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/fdtdx_coefficients.XXXXXX")"
trap 'rm -rf "${TMP}"' EXIT
"${CXX}" -O2 -std=c++17 -I"${ROOT}/include" \
  "${ROOT}/tests/coefficients_smoke.cpp" "${ROOT}/src/host/case_io.cpp" \
  "${ROOT}/src/host/coefficients.cpp" -o "${TMP}/coefficients_smoke"
"${TMP}/coefficients_smoke"
