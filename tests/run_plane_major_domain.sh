#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/scripts/load_env.sh"

NX="${DOMAIN_NX:-8}"
NY="${DOMAIN_NY:-8}"
NZ="${DOMAIN_NZ:-16}"
STEPS="${DOMAIN_STEPS:-4}"
MODE="${1:-async}"
CUDA_ARCH_VALUE="${CUDA_ARCH:-sm_80}"
OUT="${ROOT}/build/dual_domain_plane_major_precision_${NX}x${NY}x${NZ}_${STEPS}"

mkdir -p "${ROOT}/build"
"${NVCC:-nvcc}" -O3 --fmad=false -arch="${CUDA_ARCH_VALUE}" -std=c++17 \
  -DDOMAIN_NX="${NX}" -DDOMAIN_NY="${NY}" -DDOMAIN_NZ="${NZ}" \
  -DDOMAIN_STEPS="${STEPS}" -Isrc/cuda -Iinclude \
  "${ROOT}/tests/dual_domain_plane_major_precision.cu" -o "${OUT}"

exec "${OUT}" "${MODE}"
