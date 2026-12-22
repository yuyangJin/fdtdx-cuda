#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
[[ $SLURM_JOB_PARTITION == octave ]]
nvidia-smi --query-gpu=name,uuid --format=csv,noheader | grep A100
echo job="$SLURM_JOB_ID"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
exe=build/fdtd_step_kernel
reject() {
  if "$exe" "$1" "$tmp/no" x "${@:2}"; then exit 1; fi
  [[ ! -e $tmp/no ]]
}
reject --bic-m --full-grid
reject --bic-s --empty --full-grid --full-grid
reject --pillar-m --empty --width-nm 50 50
reject --bic-m --tilt-deg 0 --empty
for size in s m; do
  side=40
  if [[ $size == m ]]; then side=80; fi
  for mode in old new new old old new; do
    opts=()
    if [[ $mode == old ]]; then opts+=(--full-grid); fi
    echo "size=$size mode=$mode"
    time "$exe" "--bic-$size" "$tmp/state" x --empty "${opts[@]}"
    cmp "$tmp/state.phasor" "tests/data/bic_${side}_empty.bin"
    if [[ ! -e $tmp/full ]]; then
      mv "$tmp/state" "$tmp/full"
    else
      cmp "$tmp/state" "$tmp/full"
      rm "$tmp/state"
    fi
    echo "spectrum_and_state_match=true"
  done
  rm "$tmp/full"
done
