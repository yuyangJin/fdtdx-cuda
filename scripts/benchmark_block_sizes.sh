#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INPUT="${1:?usage: benchmark_block_sizes.sh input.bin [steps]}"
STEPS="${2:-1000}"
source "${ROOT}/scripts/load_env.sh"
TMPDIR="$(mktemp -d)"
trap 'rm -rf "${TMPDIR}"' EXIT
for threads in 64 128 256 512; do
  src="${TMPDIR}/fdtd_${threads}.cu"
  bin="${TMPDIR}/fdtd_${threads}"
  sed "s/constexpr int threads = 128;/constexpr int threads = ${threads};/" \
    "${ROOT}/src/cuda/fdtd_step_kernel.cu" > "${src}"
  nvcc -O3 --fmad=false -arch="${CUDA_ARCH:-sm_80}" "${src}" -o "${bin}"
  echo "threads_per_block=${threads}"
  "${bin}" "${INPUT}" "${TMPDIR}/out_${threads}.bin" "${STEPS}"
done
