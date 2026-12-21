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
"${BIN}" "${tmp}/case_with_aux.bin" "${nx}" "${ny}" 6 --pattern impulse \
  --pml-width 2 \
  --source "${tmp}/source.bin" --source-steps 3 --source-z 2 \
  --detector "${tmp}/detector.bin" --detector-steps 3 --monitor-z 2 >/dev/null
source_expected=$((12 + 8 + 3 * 3 * nx * ny * 4 * 2))
detector_expected=$((12 + 8 + 3 * 2 * 4))
source_actual="$(stat -c '%s' "${tmp}/source.bin")"
detector_actual="$(stat -c '%s' "${tmp}/detector.bin")"
if [[ "${source_actual}" -ne "${source_expected}" || "${detector_actual}" -ne "${detector_expected}" ]]; then
  echo "aux_generator_size_mismatch source=${source_actual}/${source_expected} detector=${detector_actual}/${detector_expected}" >&2
  exit 1
fi
echo "cpp_case_generator_check_passed=true bytes=${actual} source_bytes=${source_actual} detector_bytes=${detector_actual} shape=${nx}x${ny}x${nz}"
