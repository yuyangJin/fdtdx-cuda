#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/scripts/load_env.sh"
CASE="${1:-/home/jinyuyang/PACMAN_PROJECT/thuscc/HOLO/profiling/fdtd_M_full_case.bin}"
STEPS="${2:-16784}"

if [[ ! -x "${ROOT}/build/dual_domain_case_benchmark" ]]; then
  echo "missing build/dual_domain_case_benchmark. Run make first." >&2
  exit 1
fi

exec "${ROOT}/build/dual_domain_case_benchmark" "${CASE}" "${STEPS}" verify_async
