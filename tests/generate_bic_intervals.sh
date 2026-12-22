#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
case ${1:?empty or bars} in empty|bars) ;; *) exit 2 ;; esac
for pair in '0 104900' '104900 209800'; do
  read -r first last <<<"$pair"
  srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=48G -c8 bash -ec '
    echo job="$SLURM_JOB_ID"
    nvidia-smi --query-gpu=name --format=csv,noheader | grep A100
    python -u tests/bic_interval.py 80 "$@"
  ' _ "$1" "$first" "$last"
done
