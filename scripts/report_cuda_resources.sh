#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/scripts/load_env.sh"
ARCH="${CUDA_ARCH:-sm_80}"
nvcc -O3 --fmad=false --ptxas-options=-v -arch="${ARCH}" \
  "${ROOT}/src/cuda/fdtd_step_kernel.cu" -o /tmp/fdtdx_cuda_resource_report 2>&1 \
  | grep -E 'Function properties|registers|spill|stack|Used [0-9]+ registers'
