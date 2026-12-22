#!/usr/bin/env bash
# Compare single and dual CUDA with identical output settings.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
[[ $SLURM_JOB_PARTITION == octave ]]
echo job="$SLURM_JOB_ID" devices="${CUDA_VISIBLE_DEVICES:?}"
nvidia-smi --query-gpu=name,uuid --format=csv,noheader | grep A100
size=${1:?s, m, l or xl}
[[ $size =~ ^(s|m|l|xl)$ ]]
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
modes=(single dual dual single single dual)
if [[ $size == l ]]; then modes=(single dual); fi
for mode in "${modes[@]}"; do
  echo mode="$mode"
  args=("${FDTD_BUILD_DIR:-build}/fdtd_step_kernel" "--pillar-response-$size" "$tmp/$mode" --no-fields)
  if [[ $mode == single ]]; then
    time CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}" "${args[@]}"
  else
    time "${args[@]}" --dual-gpu
  fi
  if [[ -f $tmp/dual.json ]]; then
    for ext in x y x.empty y.empty; do
      cmp "$tmp/single.$ext.phasor" "$tmp/dual.$ext.phasor"
    done
    cmp "$tmp/single.json" "$tmp/dual.json"
    echo five_files_identical=true
  fi
done
