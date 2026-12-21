#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# JAX/Python is allowed in tests/ for producing the independent reference.
# The shipped runtime source and build recipe must remain C++/CUDA only.
if grep -RInE '(^|[^A-Za-z])(jax|python|fdtdx\.core)' \
    "${ROOT}/src" "${ROOT}/Makefile"; then
  echo "pure_cuda_runtime_check_failed" >&2
  exit 1
fi
if [[ ! -f "${ROOT}/src/cuda/fdtd_step_kernel.cu" ]]; then
  echo "missing CUDA runtime source" >&2
  exit 1
fi
echo "pure_cuda_runtime_check_passed=True"
