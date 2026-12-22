#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
[[ $SLURM_JOB_PARTITION == octave ]]
nvidia-smi --query-gpu=name,uuid --format=csv,noheader | grep A100
echo "job=$SLURM_JOB_ID"
case ${1:-prefix} in
  prefix)
    for pair in "16 7" "24 11" "32 15" "40 19" "48 23" "64 24" "128 24"; do
      read -r width depth <<<"$pair"
      tests/run_large_pillar.sh x 4096 --time-block "$width" "$depth" --plane-layout --block-graph
    done
    tests/run_large_pillar.sh x 4096 --time-block 32 15 --depth-layout
    tests/run_large_pillar.sh x 4096 --no-block-graph
    ;;
  full)
    for mode in old new new old old new; do
      opts=()
      if [[ $mode == old ]]; then opts+=(--double-buffer); fi
      echo "mode=$mode"
      tests/run_large_pillar.sh x 33568 "${opts[@]}"
    done
    ;;
  checkpoints)
    tests/run_large_pillar.sh x 18832
    tests/run_large_pillar.sh y 16784
    tests/run_large_pillar.sh y 33568
    ;;
  *) exit 2 ;;
esac
