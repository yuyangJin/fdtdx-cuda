#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
[[ $SLURM_JOB_PARTITION == octave ]]
nvidia-smi --query-gpu=name,uuid --format=csv,noheader | grep A100
echo "job=$SLURM_JOB_ID"
case ${1:?s or m} in
  s) side=40 ;;
  m) side=80 ;;
  *) exit 2 ;;
esac
case ${2:-run} in
  run|compare) ;;
  *) exit 2 ;;
esac
if [[ ${2:-run} == run ]]; then
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  for name in empty bars; do
    opts=()
    if [[ $name == empty ]]; then opts+=(--empty); fi
    echo "side=$side case=$name"
    time build/fdtd_step_kernel "--bic-$1" "$tmp/state" x "${opts[@]}"
    [[ $(stat -c %s "$tmp/state.phasor") == 5616 ]]
    cp "$tmp/state.phasor" "build/bic_${side}_$name.bin"
    rm "$tmp/state" "$tmp/state.phasor"
  done
fi
for name in empty bars; do
  file="bic_${side}_$name.bin"
  cmp "build/$file" "tests/data/$file"
  echo "$file bitwise_equal=true"
done
