#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
[[ $SLURM_JOB_PARTITION == octave ]]
nvidia-smi --query-gpu=name,uuid --format=csv,noheader | grep A100
echo job="$SLURM_JOB_ID"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
exe=${FDTD_BUILD_DIR:-build}/fdtd_step_kernel
reject() {
  if "$exe" "--pillar-$1" "$tmp/no" x "${@:2}"; then exit 1; fi
  [[ ! -e $tmp/no ]]
}
reject s --double-buffer --plane-layout
reject m --plane-layout --depth-layout
reject m --double-buffer --plane-layout
reject xl --time-block 64 24 --plane-layout
reject l --time-block 24 8 --depth-layout
# A source and material interface away from integer grid lines. Exercise
# capture threshold, exact batch multiples, tail, and no graph.
for steps in 1 47 48 49 811; do
  for layout in plane depth; do
    "$exe" --pillar-m "$tmp/$layout" y --steps "$steps" --width-nm 203.75 117.5 "--$layout-layout"
  done
  cmp "$tmp/plane" "$tmp/depth"
  cmp "$tmp/plane.phasor" "$tmp/depth.phasor"
  echo "steps=$steps layouts_bitwise_equal=true"
done
check() {
  local pol=$1 ref=$2
  shift 2
  echo "pol=$pol options=$*"
  time "$exe" --pillar-m "$tmp/state" "$pol" "$@"
  cat "$tmp/state" "$tmp/state.phasor" | cmp - "tests/data/$ref"
  echo state_and_phasor_bitwise_equal=true
  rm "$tmp/state" "$tmp/state.phasor"
}
check y upstream_m_y.bin
check y upstream_m_y.bin --no-block-graph --plane-layout
for mode in old new new old old new; do
  opts=()
  if [[ $mode == old ]]; then opts+=(--depth-layout); fi
  check x upstream_m.bin "${opts[@]}"
done
