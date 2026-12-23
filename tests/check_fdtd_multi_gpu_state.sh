#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/scripts/load_env.sh"
CASE="${1:-/home/jinyuyang/PACMAN_PROJECT/thuscc/HOLO/profiling/fdtd_M_full_case.bin}"
STEPS="${2:-1024}"
SOURCE="${3:-}"

if [[ ! -x "${ROOT}/build/fdtd_multi_gpu" ]]; then
  echo "missing build/fdtd_multi_gpu. Run make first." >&2
  exit 1
fi

tmp="$(mktemp -d "${TMPDIR:-/tmp}/fdtd-multi-gpu.XXXXXX")"
trap 'rm -rf "${tmp}"' EXIT
if [[ -n "${SOURCE}" ]]; then
  "${ROOT}/build/fdtd_multi_gpu" "${CASE}" "${tmp}/multi.bin" "${STEPS}" "${SOURCE}"
  # The unmodified fdtdx reference retains all six CPML auxiliary arrays.
  "${ROOT}/build/fdtd_step_kernel" "${CASE}" "${tmp}/single.bin" "${STEPS}" "${SOURCE}" --dense-psi >/dev/null
else
  "${ROOT}/build/fdtd_multi_gpu" "${CASE}" "${tmp}/multi.bin" "${STEPS}"
  # The unmodified fdtdx reference retains all six CPML auxiliary arrays.
  "${ROOT}/build/fdtd_step_kernel" "${CASE}" "${tmp}/single.bin" "${STEPS}" --dense-psi >/dev/null
fi
exec "${CONDA_PREFIX}/bin/python" "${ROOT}/tests/compare_state.py" "${tmp}/single.bin" "${tmp}/multi.bin"
