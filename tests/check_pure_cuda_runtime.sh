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
for binary in fdtd_step_kernel fdtd_multi_gpu; do
  if [[ -x "${ROOT}/build/${binary}" ]] &&
     ldd "${ROOT}/build/${binary}" | grep -Eiq 'python|jax|xla'; then
    echo "${binary} has a Python/JAX dependency" >&2
    exit 1
  fi
done
echo "pure_cuda_runtime_check_passed=True"
