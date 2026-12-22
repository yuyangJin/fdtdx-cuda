#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
[[ $SLURM_JOB_PARTITION == octave ]]
echo job="$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,uuid --format=csv,noheader | grep A100
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
exe=build/fdtd_step_kernel
case ${1:?l or xl} in
  l) end=16784; file=segment_l; ending=_16784 ;;
  xl) end=8392; file=upstream_xl; ending="" ;;
  *) exit 2 ;;
esac
for pol in x y; do
  suffix=""
  if [[ $pol == y ]]; then suffix=_y; fi
  ref="tests/data/empty/$file$suffix$ending.bin"
  for mode in line grid; do
    opts=()
    if [[ $mode == grid ]]; then opts+=(--full-grid); fi
    echo "$1 $pol steps=$end mode=$mode"
    time "$exe" "--pillar-$1" "$tmp/state" "$pol" --empty --steps "$end" "${opts[@]}"
    cat "$tmp/state" "$tmp/state.phasor" | cmp - "$ref"
    echo all_fields_and_phasor_match=true
  done
done
