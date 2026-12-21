#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${ROOT}/build/fdtd_case_generator"
if [[ ! -x "${BIN}" ]]; then
  echo "missing ${BIN}. run make first" >&2
  exit 2
fi
tmp="$(mktemp -d "${TMPDIR:-/tmp}/fdtdx-cpp-generator.XXXXXX")"
trap 'rm -rf "${tmp}"' EXIT
nx=5; ny=4; nz=3
"${BIN}" "${tmp}/case.bin" "${nx}" "${ny}" "${nz}" --pattern impulse --seed 7 --lossless
expected=$((12 + 48 * nx * ny * nz * 4))
actual="$(stat -c '%s' "${tmp}/case.bin")"
if [[ "${actual}" -ne "${expected}" ]]; then
  echo "generator_size_mismatch expected=${expected} actual=${actual}" >&2
  exit 1
fi
echo "cpp_case_generator_check_passed=true bytes=${actual} shape=${nx}x${ny}x${nz}"
