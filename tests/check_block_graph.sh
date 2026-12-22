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
run() {
  local size=$1 pol=$2 ref=$3
  shift 3
  echo "size=$size pol=$pol flags=$*"
  time "$exe" "--pillar-$size" "$tmp/state" "$pol" "$@"
  cat "$tmp/state" "$tmp/state.phasor" | cmp - "tests/data/$ref"
  echo state_and_phasor_bitwise_equal=true
  rm "$tmp/state" "$tmp/state.phasor"
}
if "$exe" --pillar-m "$tmp/state" x --double-buffer --block-graph; then exit 1; fi
if "$exe" --pillar-m "$tmp/state" x --block-graph --no-block-graph; then exit 1; fi
# Exact multiple, odd tail, and a large monitor reduction.
run s x upstream_s.bin --time-block 32 8 --block-graph
run s y upstream_s_y.bin --time-block 64 13 --block-graph
run xl x upstream_xl.bin --time-block 128 24 --block-graph
run l x segment_l_4096.bin --time-block 128 24 --block-graph --steps 4096
run m y upstream_m_y.bin
for mode in old new new old old new; do
  opts=()
  if [[ $mode == old ]]; then opts+=(--no-block-graph); fi
  run m x upstream_m.bin "${opts[@]}"
done
