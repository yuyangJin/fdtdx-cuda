#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/scripts/load_env.sh"
PY="${CONDA_PREFIX}/bin/python"
BIN="${ROOT}/build/fdtd_step_kernel"
DATA="${ROOT}/tests/data/stepwise"
mkdir -p "${DATA}"

# Recreate the same initial state for every prefix length.  The reference is
# always produced by unmodified fdtdx, so a failure identifies the first
# temporal prefix whose CUDA state differs from the reference state.
NX=9; NY=8; NZ=11; SEED=20261221; MAX_STEPS=8
run_prefix_family() {
  local family="$1" pattern="$2" mode="${3:-}" max_steps="$4"
  for steps in $(seq 1 "${max_steps}"); do
    name="${family}_prefix_${steps}"
  "${PY}" "${ROOT}/tests/generate_original_fdtdx_case.py" \
    --nx "${NX}" --ny "${NY}" --nz "${NZ}" --steps "${steps}" \
    --seed "${SEED}" --pattern "${pattern}" ${mode} \
    --output "${DATA}/${name}_case.bin" --expected "${DATA}/${name}_expected.bin"
  "${BIN}" "${DATA}/${name}_case.bin" "${DATA}/${name}_cuda.bin" "${steps}"
  "${PY}" "${ROOT}/tests/compare_state.py" \
    "${DATA}/${name}_expected.bin" "${DATA}/${name}_cuda.bin"
  done
}
run_prefix_family impulse impulse "" 8
run_prefix_family extreme extreme "" 4
run_prefix_family impulse_lossless impulse --lossless 8
run_prefix_family random random "" 4
run_prefix_family checkerboard checkerboard "" 4
run_prefix_family sparse sparse "" 4
echo "stepwise_precision_passed families=6 prefixes=32 shape=${NX}x${NY}x${NZ}"
