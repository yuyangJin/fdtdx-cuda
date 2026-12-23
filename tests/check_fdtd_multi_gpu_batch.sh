#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CASE="${1:-/home/jinyuyang/PACMAN_PROJECT/thuscc/HOLO/profiling/fdtd_M_full_case.bin}"
STEPS="${2:-1023}"
SOURCE="${3:-/home/jinyuyang/PACMAN_PROJECT/thuscc/HOLO/profiling/fdtd_M_full_source.bin}"

# The default 16-step batching deliberately uses a non-multiple step count so
# the final partial batch is covered by the regression.
export FDTD_BATCH_DEPTH="${FDTD_BATCH_DEPTH:-16}"
exec "${ROOT}/tests/check_fdtd_multi_gpu_state.sh" "${CASE}" "${STEPS}" "${SOURCE}"
