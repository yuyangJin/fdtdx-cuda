#!/usr/bin/env bash
# First argument is grid size, second is the executable built at #72.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
[[ $SLURM_JOB_PARTITION == octave ]]
echo job="$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,uuid --format=csv,noheader | grep A100
size=${1:?s, m or xl}
[[ $size == s || $size == m || $size == xl ]]
old=${2:?path to baseline executable}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for mode in old new new old old new; do
  exe=build/fdtd_step_kernel
  if [[ $mode == old ]]; then exe=$old; fi
  echo mode="$mode"
  time "$exe" "--pillar-response-$size" "$tmp/$mode"
  if [[ -f $tmp/new.json ]]; then
    for ext in x y x.empty y.empty; do
      cmp "$tmp/old.$ext" "$tmp/new.$ext"
      cmp "$tmp/old.$ext.phasor" "$tmp/new.$ext.phasor"
    done
    cmp "$tmp/old.json" "$tmp/new.json"
    echo nine_files_identical=true
  fi
done
