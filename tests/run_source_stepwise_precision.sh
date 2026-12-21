#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/scripts/load_env.sh"
PY="${CONDA_PREFIX}/bin/python"
BIN="${ROOT}/build/fdtd_step_kernel"
DATA="${ROOT}/tests/data/source_stepwise"
mkdir -p "${DATA}"
NX=7; NY=6; NZ=8; MAX_STEPS=32
CASE="${DATA}/cpp_source_case.bin"
SOURCE="${DATA}/cpp_source.bin"
"${ROOT}/build/fdtd_case_generator" "${CASE}" "${NX}" "${NY}" "${NZ}" \
  --pattern random --pml-width 2 --seed 123 \
  --source "${SOURCE}" --source-steps "${MAX_STEPS}" --source-z 2 >/dev/null

for steps in $(seq 1 "${MAX_STEPS}"); do
  "${PY}" "${ROOT}/tests/generate_original_fdtdx_case.py" \
    --input "${CASE}" --source "${SOURCE}" --steps "${steps}" \
    --output "${DATA}/prefix_${steps}_roundtrip.bin" \
    --expected "${DATA}/prefix_${steps}_expected.bin" >/dev/null
done

prefix="${DATA}/cuda_checkpoint"
rm -f "${prefix}"_step_*.bin
"${BIN}" "${CASE}" "${DATA}/cuda_final.bin" "${MAX_STEPS}" "${SOURCE}" \
  --checkpoint-prefix "${prefix}" >/dev/null

for steps in $(seq 1 "${MAX_STEPS}"); do
  set +e
  "${PY}" "${ROOT}/tests/compare_state.py" \
    "${DATA}/prefix_${steps}_expected.bin" \
    "${prefix}_step_$(printf '%06d' "${steps}").bin" >/dev/null
  rc=$?
  set -e
  if [[ "${rc}" -ne 0 ]]; then
    echo "source_stepwise_first_mismatch_step=${steps}"
    exit 1
  fi
done
echo "source_stepwise_precision_passed=true steps=${MAX_STEPS}"
