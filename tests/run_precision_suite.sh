#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/scripts/load_env.sh"
echo "precision_git_commit=$(git -C "${ROOT}" rev-parse HEAD)"
echo "precision_git_branch=$(git -C "${ROOT}" branch --show-current)"
"${ROOT}/tests/check_cpp_generator.sh"
PY="${CONDA_PREFIX}/bin/python"
BIN="${ROOT}/build/fdtd_step_kernel"
DATA="${ROOT}/tests/data"
mkdir -p "${DATA}"

run_case() {
  local name="$1" nx="$2" ny="$3" nz="$4" steps="$5" seed="$6" mode="${7:-}" pattern="${8:-random}"
    if [[ "${STRUCTURED_ONLY:-0}" == "1" && "$name" != zero_* && "$name" != constant_* && "$name" != impulse_* && "$name" != extreme_* && "$name" != degenerate_* && "$name" != thin_z_* && "$name" != checkerboard_* && "$name" != sparse_* && "$name" != ramp_* && "$name" != sinusoid_* ]]; then
    return 0
  fi
  "${PY}" "${ROOT}/tests/generate_original_fdtdx_case.py" \
    --nx "${nx}" --ny "${ny}" --nz "${nz}" --steps "${steps}" --seed "${seed}" \
    ${mode} --pattern "${pattern}" --output "${DATA}/${name}_case.bin" --expected "${DATA}/${name}_expected.bin"
  "${BIN}" "${DATA}/${name}_case.bin" "${DATA}/${name}_cuda.bin" "${steps}" ${mode}
  "${PY}" "${ROOT}/tests/compare_state.py" \
    "${DATA}/${name}_expected.bin" "${DATA}/${name}_cuda.bin"
}

run_case random_17x13x23_s1 17 13 23 1 20261221
run_case random_17x13x23_s16 17 13 23 16 20261221
run_case lossless_19x11x17_s16 19 11 17 16 20261221 --lossless
run_case random_23x17x31_s4 23 17 31 4 7
run_case lossless_11x9x15_s2 11 9 15 2 99 --lossless
run_case seed_3_13x15x19_s3 13 15 19 3 3
run_case seed_41_15x10x21_s5 15 10 21 5 41
run_case seed_777_9x14x17_s2 9 14 17 2 777 --lossless
run_case long_13x11x17_s100 13 11 17 100 314159
# Structured inputs exercise local update regions with minimal temporal depth.
run_case zero_8x7x9_s3 8 7 9 3 1 "" zero
run_case impulse_9x8x11_s4 9 8 11 4 2 "" impulse
run_case extreme_7x10x13_s2 7 10 13 2 3 "" extreme
run_case impulse_lossless_12x9x14_s8 12 9 14 8 4 --lossless impulse
run_case zero_lossy_10x12x8_s5 10 12 8 5 5 "" zero
run_case degenerate_x1_1x7x9_s3 1 7 9 3 6 "" impulse
run_case degenerate_y1_8x1x9_s3 8 1 9 3 7 "" impulse
run_case thin_z_7x9x2_s4 7 9 2 4 8 "" random
# Spatially structured fields catch neighbor-order and periodic-wrap errors
# that independent random values can leave hidden through cancellation.
run_case checkerboard_10x9x8_s3 10 9 8 3 10 "" checkerboard
run_case sparse_12x10x9_s6 12 10 9 6 11 "" sparse
run_case checkerboard_lossless_9x8x7_s4 9 8 7 4 12 --lossless checkerboard
run_case ramp_11x10x9_s3 11 10 9 3 13 "" ramp
run_case sinusoid_12x9x10_s4 12 9 10 4 14 "" sinusoid
run_case constant_8x7x9_s3 8 7 9 3 15 "" constant
run_case degenerate_z_8x7x1_s3 8 7 1 3 16 "" constant

# This case starts from a pure C++ generated input.  The expected state is
# still produced by unmodified fdtdx, so it validates both the binary boundary
# and the CUDA CPML update on a structured profile.
cpp_case_name=cpp_cpml_7x6x8_s3
"${ROOT}/build/fdtd_case_generator" "${DATA}/${cpp_case_name}_case.bin" 7 6 8 \
  --pattern random --pml-width 2 --seed 17
"${PY}" "${ROOT}/tests/generate_original_fdtdx_case.py" \
  --input "${DATA}/${cpp_case_name}_case.bin" --steps 3 \
  --output "${DATA}/${cpp_case_name}_roundtrip.bin" \
  --expected "${DATA}/${cpp_case_name}_expected.bin"
cmp "${DATA}/${cpp_case_name}_case.bin" "${DATA}/${cpp_case_name}_roundtrip.bin"
"${BIN}" "${DATA}/${cpp_case_name}_case.bin" "${DATA}/${cpp_case_name}_cuda.bin" 3
"${PY}" "${ROOT}/tests/compare_state.py" \
  "${DATA}/${cpp_case_name}_expected.bin" "${DATA}/${cpp_case_name}_cuda.bin"

cpp_case_name=cpp_source_cpml_7x6x8_s3
"${ROOT}/build/fdtd_case_generator" "${DATA}/${cpp_case_name}_case.bin" 7 6 8 \
  --pattern random --pml-width 2 --seed 18 \
  --source "${DATA}/${cpp_case_name}_source.bin" --source-steps 3 --source-z 2
"${PY}" "${ROOT}/tests/generate_original_fdtdx_case.py" \
  --input "${DATA}/${cpp_case_name}_case.bin" --source "${DATA}/${cpp_case_name}_source.bin" --steps 3 \
  --output "${DATA}/${cpp_case_name}_roundtrip.bin" \
  --expected "${DATA}/${cpp_case_name}_expected.bin"
cmp "${DATA}/${cpp_case_name}_case.bin" "${DATA}/${cpp_case_name}_roundtrip.bin"
"${BIN}" "${DATA}/${cpp_case_name}_case.bin" "${DATA}/${cpp_case_name}_cuda.bin" 3 \
  "${DATA}/${cpp_case_name}_source.bin"
"${PY}" "${ROOT}/tests/compare_state.py" \
  "${DATA}/${cpp_case_name}_expected.bin" "${DATA}/${cpp_case_name}_cuda.bin"

# Named short-sequence cases are real executions, rather than labels for a
# planned test.  They keep the coverage table directly auditable while using
# small domains and short temporal prefixes.
run_case random_17x13x23_1step 17 13 23 1 20261221
run_case random_17x13x23_16step 17 13 23 16 20261221
run_case lossless_19x11x17_16step 19 11 17 16 20261221 --lossless
run_case lossy_19x11x17_16step 19 11 17 16 20261222
run_case cpml_two_sided_23x17x31_16step 23 17 31 16 7
run_case source_plane_23x17x31_16step 23 17 31 16 8 "" impulse
run_case checkerboard_9x8x11_4step 9 8 11 4 9 "" checkerboard
run_case sparse_9x8x11_4step 9 8 11 4 10 "" sparse

# Detector paths share the same FDTD state update.  Keep this regression in the
# main suite so serial, fast, and record reductions are checked together.
"${ROOT}/tests/run_detector_precision.sh"
