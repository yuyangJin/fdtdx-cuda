#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/scripts/load_env.sh"
BIN="${ROOT}/build/fdtd_step_kernel"
PY="${CONDA_PREFIX}/bin/python"
DATA="${ROOT}/tests/data"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/fdtdx-warp-z.XXXXXX")"
trap 'rm -rf "${tmp}"' EXIT

compare_case() {
  local case_file="$1" expected_file="$2" steps="$3" mode="${4:-}"
  "${BIN}" "${DATA}/${case_file}" "${tmp}/warp.bin" "${steps}" ${mode} \
    --warp-z-neighbors >/dev/null
  "${PY}" "${ROOT}/tests/compare_state.py" \
    "${DATA}/${expected_file}" "${tmp}/warp.bin"
}

compare_case random_17x13x23_s1_case.bin random_17x13x23_s1_expected.bin 1
compare_case random_17x13x23_s16_case.bin random_17x13x23_s16_expected.bin 16
compare_case cpml_two_sided_23x17x31_16step_case.bin cpml_two_sided_23x17x31_16step_expected.bin 16
compare_case subnormal_9x8x11_s4_case.bin subnormal_9x8x11_s4_expected.bin 4
compare_case cpp_source_cpml_7x6x8_s3_case.bin cpp_source_cpml_7x6x8_s3_expected.bin 3 \
  "${DATA}/cpp_source_cpml_7x6x8_s3_source.bin"

# The opt-out must remain available as a bitwise-compatible rollback path.
"${BIN}" "${DATA}/random_17x13x23_s16_case.bin" "${tmp}/warp_random.bin" 16 \
  --warp-z-neighbors >/dev/null
"${BIN}" "${DATA}/random_17x13x23_s16_case.bin" "${tmp}/shared.bin" 16 \
  --no-warp-z-neighbors >/dev/null
cmp "${tmp}/shared.bin" "${tmp}/warp_random.bin"

echo "warp_z_precision_passed=true"
