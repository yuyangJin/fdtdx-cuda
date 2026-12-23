#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/scripts/load_env.sh"
CASE="${1:-/home/jinyuyang/PACMAN_PROJECT/thuscc/HOLO/profiling/fdtd_M_full_case.bin}"
STEPS="${2:-16784}"
SOURCE="${3:-/home/jinyuyang/PACMAN_PROJECT/thuscc/HOLO/profiling/fdtd_M_full_source.bin}"
BIN="${ROOT}/build/fdtd_multi_gpu"
if [[ ! -x "${BIN}" ]]; then
  echo "missing ${BIN}. Run make first." >&2
  exit 1
fi

read -r -a DEPTHS <<< "${BATCH_DEPTHS:-1 8 16 32 64}"
for depth in "${DEPTHS[@]}"; do
  echo "batch_depth=${depth}"
  FDTD_BATCH_DEPTH="${depth}" "${BIN}" "${CASE}" \
    "${TMPDIR:-/tmp}/fdtd_multi_gpu_batch_${depth}.bin" "${STEPS}" "${SOURCE}" 2>&1 \
    | grep '^fdtd_multi_gpu_completed='
done
