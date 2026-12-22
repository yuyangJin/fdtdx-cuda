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
case ${1:?s or m} in
  s) old=64; candidates=(32 64 160 320 800) ;;
  m) old=128; candidates=(32 64 128 160 256 320 640 800) ;;
  *) exit 2 ;;
esac
reject() {
  if "$exe" "--pillar-$1" "$tmp/bad" x "${@:2}"; then exit 1; fi
  [[ ! -e $tmp/bad ]]
}
for value in 0 33 96 2048 160x; do reject "$1" --plane-threads "$value"; done
reject s --plane-threads 128
reject m --plane-threads 160 --depth-layout
reject s --in-place --plane-threads 160
reject m --plane-threads 160 --plane-threads 160
run() {
  local pol=$1 suffix=""
  shift
  if [[ $pol == y ]]; then suffix=_y; fi
  time "$exe" "--pillar-$size" "$tmp/out" "$pol" "$@"
  cat "$tmp/out" "$tmp/out.phasor" | cmp - "tests/data/upstream_${size}$suffix.bin"
  echo state_and_phasor_bitwise_equal=true
}
size=$1
run y
if [[ ${2:-} == sweep ]]; then
  for value in "${candidates[@]}"; do run x --plane-threads "$value"; done
fi
for mode in old new new old old new; do
  opts=()
  if [[ $mode == old ]]; then opts+=(--plane-threads "$old"); fi
  echo mode="$mode"
  run x "${opts[@]}"
done
