#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/scripts/load_env.sh"
PY="${CONDA_PREFIX}/bin/python"
BIN="${ROOT}/build/fdtd_step_kernel"
GEN="${ROOT}/build/fdtd_case_generator"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/fdtdx_detector_precision.XXXXXX")"
trap 'rm -rf "${tmp}"' EXIT

"${GEN}" "${tmp}/case.bin" 17 13 23 \
  --pattern impulse --seed 41 --pml-width 3 \
  --source "${tmp}/source.bin" --source-steps 8 --source-z 12 \
  --detector "${tmp}/detector.bin" --detector-steps 8 --monitor-z 10 >/dev/null

"${PY}" "${ROOT}/tests/generate_original_fdtdx_case.py" \
  --input "${tmp}/case.bin" --source "${tmp}/source.bin" --steps 8 \
  --output "${tmp}/roundtrip.bin" --expected "${tmp}/expected.bin"
cmp "${tmp}/case.bin" "${tmp}/roundtrip.bin"

"${BIN}" "${tmp}/case.bin" "${tmp}/serial.bin" 8 \
  "${tmp}/source.bin" "${tmp}/detector.bin"
"${BIN}" "${tmp}/case.bin" "${tmp}/fast.bin" 8 \
  "${tmp}/source.bin" "${tmp}/detector.bin" --fast-detector
"${BIN}" "${tmp}/case.bin" "${tmp}/record.bin" 8 \
  "${tmp}/source.bin" "${tmp}/detector.bin" --record-detector

"${PY}" "${ROOT}/tests/compare_state.py" "${tmp}/expected.bin" "${tmp}/serial.bin"
"${PY}" "${ROOT}/tests/verify_detector_paths.py" \
  --serial "${tmp}/serial.bin" --fast "${tmp}/fast.bin"
"${PY}" "${ROOT}/tests/verify_detector_paths.py" \
  --serial "${tmp}/serial.bin" --fast "${tmp}/record.bin"
"${PY}" "${ROOT}/tests/check_detector_z.py"
echo "detector_precision_passed=true"
