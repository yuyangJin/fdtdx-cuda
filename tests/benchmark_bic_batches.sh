#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
[[ $SLURM_JOB_PARTITION == octave ]]
echo job="$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,uuid --format=csv,noheader | grep A100
size=${1:?s or m}
case $size in
  s) side=40 ;;
  m) side=80 ;;
  *) exit 2 ;;
esac
baseline=${2:?path to previous executable}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for mode in old new new old old new; do
  echo mode="$mode"
  exe=build/fdtd_step_kernel
  if [[ $mode == old ]]; then exe=$baseline; fi
  time "$exe" "--bic-pair-$size" "$tmp/$mode" x
  for name in bars empty; do
    cmp "$tmp/$mode.$name.phasor" "tests/data/bic_${side}_$name.bin"
  done
  cmp "$tmp/$mode.csv" "docs/data/bic_$size.csv"
  if [[ -e $tmp/new.csv ]]; then
    cmp "$tmp/new.bars" "$tmp/old.bars"
    cmp "$tmp/new.empty" "$tmp/old.empty"
  fi
  echo verified=true
done
