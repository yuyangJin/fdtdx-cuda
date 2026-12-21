#!/usr/bin/env bash
set -euo pipefail

# Run on an already allocated GPU node.  The build architecture is derived
# from the first visible device unless CUDA_ARCH is explicitly supplied.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/scripts/load_env.sh"

# GPU workloads for this project must run on an A100 in the octave partition.
# Fail early when this entrypoint is launched outside the required GPU partition.
# Requiring the variable to be present also prevents accidental login-node runs.
if [[ "${SLURM_JOB_PARTITION:-}" != "octave" ]]; then
  echo "run_gpu_precision: expected Slurm partition octave, got ${SLURM_JOB_PARTITION:-unset}" >&2
  exit 2
fi

if [[ -z "${CUDA_ARCH:-}" ]]; then
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "run_gpu_precision: nvidia-smi is required on a GPU node" >&2
    exit 2
  fi
  capability="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader,nounits | head -n1 | tr -d '[:space:]')"
  if [[ ! "${capability}" =~ ^[0-9]+\.[0-9]+$ ]]; then
    echo "run_gpu_precision: cannot determine compute capability" >&2
    exit 2
  fi
  CUDA_ARCH="sm_${capability/./}"
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  gpu_name="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | sed 's/[[:space:]]*$//')"
  if [[ "${gpu_name}" != *"A100"* ]]; then
    echo "run_gpu_precision: expected an NVIDIA A100, got ${gpu_name}" >&2
    exit 2
  fi
  echo "gpu_name=${gpu_name}"
fi

echo "gpu_precision_arch=${CUDA_ARCH}"
echo "git_commit=$(git -C "${ROOT}" rev-parse HEAD)"
echo "git_branch=$(git -C "${ROOT}" branch --show-current)"
echo "nvcc_version=$(nvcc --version 2>/dev/null | tail -1 || true)"
make -C "${ROOT}" CUDA_ARCH="${CUDA_ARCH}"
"${ROOT}/tests/run_precision_suite.sh"
