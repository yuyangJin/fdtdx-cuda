#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/scripts/load_env.sh"
PY="${CONDA_PREFIX}/bin/python"
BIN="${ROOT}/build/fdtd_step_kernel"
BASE="/home/jinyuyang/PACMAN_PROJECT/thuscc/HOLO/profiling"
CASE="${BASE}/fdtd_M_full_case.bin"
SOURCE="${BASE}/fdtd_M_full_source.bin"
DATA="${ROOT}/tests/data/full_source_prefix"
mkdir -p "${DATA}"

for steps in 1 2 4 8 16 32 64 128 256 512 1024; do
  profile_args=()
  if [[ -n "${FDTD_REFERENCE_PROFILE:-}" ]]; then
    profile_args=(--profile "${FDTD_REFERENCE_PROFILE}")
  fi
  FDTD_REFERENCE_PLATFORM=cuda "${PY}" "${ROOT}/tests/generate_original_fdtdx_case.py" \
    --input "${CASE}" --source "${SOURCE}" --steps "${steps}" \
    "${profile_args[@]}" \
    --output "${DATA}/prefix_${steps}_roundtrip.bin" \
    --expected "${DATA}/prefix_${steps}_expected.bin"
  "${BIN}" "${CASE}" "${DATA}/prefix_${steps}_cuda.bin" "${steps}" "${SOURCE}" >/dev/null
  set +e
  "${PY}" "${ROOT}/tests/compare_state.py" \
    "${DATA}/prefix_${steps}_expected.bin" "${DATA}/prefix_${steps}_cuda.bin"
  rc=$?
  set -e
  echo "full_source_prefix_steps=${steps} compare_exit=${rc}"
done
