#!/usr/bin/env bash
# One interval per Slurm allocation. Both endpoints are absolute step indices.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
[[ ${SLURM_JOB_PARTITION:-} == octave ]]
nvidia-smi --query-gpu=name --format=csv,noheader | grep A100
echo "job=$SLURM_JOB_ID"
export FDTD_SIZE=${1:?size} FDTD_POL=${2:?polarization} FDTD_BEGIN=${3:?begin} FDTD_END=${4:?end}
time python -u tests/original_m.py
