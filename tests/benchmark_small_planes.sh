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
run() {
  local name=$1 mode=$2
  shift 2
  echo "case=$name mode=$mode"
  time "$exe" "--$name-s" "$tmp/state" x "$@"
  if [[ $name == bic ]]; then
    cmp "$tmp/state.phasor" tests/data/bic_40_bars.bin
    if [[ ! -e $tmp/full ]]; then
      mv "$tmp/state" "$tmp/full"
    else
      cmp "$tmp/state" "$tmp/full"
    fi
  else
    cat "$tmp/state" "$tmp/state.phasor" | cmp - tests/data/upstream_s.bin
  fi
  rm -f "$tmp/state" "$tmp/state.phasor"
  echo state_and_phasor_match=true
}
for name in pillar bic; do
  for mode in old new new old old new; do
    opts=()
    if [[ $mode == old ]]; then opts+=(--in-place); fi
    run "$name" "$mode" "${opts[@]}"
  done
done
run pillar direct --plane-layout --no-block-graph
run pillar split --plane-layout --time-block 128 24 --block-graph
# A symmetric x-polarized input can hide a changed reduction order.
# check_pillar_widths.py separately checks the default against upstream.
for mode in old new; do
  opts=()
  if [[ $mode == old ]]; then opts+=(--in-place); fi
  "$exe" --pillar-s "$tmp/$mode" y --width-nm 203.75 117.5 "${opts[@]}"
done
cmp "$tmp/old" "$tmp/new"
cmp "$tmp/old.phasor" "$tmp/new.phasor"
echo asymmetric_y_matches_fallback=true
