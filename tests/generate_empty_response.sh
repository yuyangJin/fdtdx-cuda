#!/usr/bin/env bash
# Run from login node. Keep empty checkpoints separate from the physical pillar.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
case ${1:?l or xl} in
  l) ends=(16784 33568) ;;
  xl) ends=(8392) ;;
  *) exit 2 ;;
esac
[[ ${2:?x or y} == x || $2 == y ]]
export FDTD_REF_DIR="$PWD/tests/data/empty" FDTD_SIZE=$1 FDTD_POL=$2
mkdir -p "$FDTD_REF_DIR"
export FDTD_BEGIN=0
for end in "${ends[@]}"; do
  export FDTD_END=$end
  srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=48G -c8 bash -ec '
    echo job=$SLURM_JOB_ID
    nvidia-smi --query-gpu=name --format=csv,noheader | grep A100
    source scripts/load_env.sh
    python -u tests/original_m.py --empty-reference
  '
  export FDTD_BEGIN=$end
done
