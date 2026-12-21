#!/usr/bin/env bash
_FDTD_CUDA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
_FDTD_CUDA_ENV="/home/jinyuyang/PACMAN_PROJECT/thuscc/HOLO/.conda/env"
if [[ ! -f /home/jinyuyang/PACMAN_PROJECT/miniconda3/etc/profile.d/conda.sh ]]; then
  echo "fdtdx-cuda: Miniconda not found" >&2; return 1
fi
source /home/jinyuyang/PACMAN_PROJECT/miniconda3/etc/profile.d/conda.sh
if [[ ! -d "${_FDTD_CUDA_ENV}" ]]; then
  echo "fdtdx-cuda: Python environment missing at ${_FDTD_CUDA_ENV}" >&2; return 1
fi
conda activate "${_FDTD_CUDA_ENV}"
if [[ -f /opt/spack/share/spack/setup-env.sh ]]; then
  source /opt/spack/share/spack/setup-env.sh
  spack load /cext65e 2>/dev/null || true
  spack load cuda@12.4.1/tfixde2 2>/dev/null || true
fi
export PYTHONNOUSERSITE=1
export JAX_PLATFORMS=cpu
export FDTD_CUDA_ROOT="${_FDTD_CUDA_ROOT}"
