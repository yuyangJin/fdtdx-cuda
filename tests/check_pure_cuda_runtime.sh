#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# JAX/Python is allowed in tests/ for producing the independent reference.
# The shipped runtime source and build recipe must remain C++/CUDA only.
if grep -RInE '(^|[^A-Za-z])(jax|python|fdtdx\.core)' \
    "${ROOT}/src" "${ROOT}/Makefile" "${ROOT}/CMakeLists.txt"; then
  echo "pure_cuda_runtime_check_failed" >&2
  exit 1
fi
if [[ ! -f "${ROOT}/src/cuda/fdtd_step_kernel.cu" ]]; then
  echo "missing CUDA runtime source" >&2
  exit 1
fi
if [[ -x "${ROOT}/build/fdtd_step_kernel" ]]; then
  if ldd "${ROOT}/build/fdtd_step_kernel" | grep -Eiq 'python|jax|xla'; then
    echo "runtime binary has a Python/JAX dependency" >&2
    exit 1
  fi
fi
echo "pure_cuda_runtime_check_passed=True"
