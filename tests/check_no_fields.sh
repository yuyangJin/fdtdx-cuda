#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
[[ $SLURM_JOB_PARTITION == octave ]]
echo job="$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,uuid --format=csv,noheader | grep A100
size=${1:?s, m, l or xl}
shift
[[ $size =~ ^(s|m|l|xl)$ ]]
exe=${FDTD_BUILD_DIR:-build}/fdtd_step_kernel
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
modes=(full compact compact full full compact)
if [[ $size == l ]]; then modes=(full compact); fi
for mode in "${modes[@]}"; do
  opts=()
  if [[ $mode == compact ]]; then opts+=(--no-fields); fi
  echo mode="$mode"
  time "$exe" "--pillar-response-$size" "$tmp/$mode" "$@" "${opts[@]}"
  if [[ -f $tmp/compact.json ]]; then
    for ext in x y x.empty y.empty; do
      [[ -s $tmp/full.$ext && ! -e $tmp/compact.$ext ]]
      cmp "$tmp/full.$ext.phasor" "$tmp/compact.$ext.phasor"
    done
    cmp "$tmp/full.json" "$tmp/compact.json"
    echo five_files_identical=true
  fi
done
