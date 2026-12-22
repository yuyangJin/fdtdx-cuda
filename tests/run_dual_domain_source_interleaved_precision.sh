#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/scripts/load_env.sh"
CASE="${1:-/home/jinyuyang/PACMAN_PROJECT/thuscc/HOLO/profiling/fdtd_M_full_case.bin}"
SOURCE="${2:-/home/jinyuyang/PACMAN_PROJECT/thuscc/HOLO/profiling/fdtd_M_full_source.bin}"
STEPS="${3:-1024}"
MODE="${4:-async}"

if [[ ! -x "${ROOT}/build/dual_domain_case_source_interleaved_precision" ]]; then
  echo "missing build/dual_domain_case_source_interleaved_precision. Run make first." >&2
  exit 1
fi

exec "${ROOT}/build/dual_domain_case_source_interleaved_precision" "${CASE}" "${SOURCE}" "${STEPS}" "${MODE}"
