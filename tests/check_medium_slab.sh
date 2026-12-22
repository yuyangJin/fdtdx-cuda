#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
[[ $SLURM_JOB_PARTITION == octave ]]
echo job="$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,uuid --format=csv,noheader | grep A100
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
exe=${FDTD_BUILD_DIR:-build}/fdtd_step_kernel
for pol in x y; do
  suffix=""
  if [[ $pol == y ]]; then suffix=_y; fi
  "$exe" --pillar-m "$tmp/state" "$pol"
  cat "$tmp/state" "$tmp/state.phasor" | cmp - "tests/data/upstream_m$suffix.bin"
  echo "$pol upstream_all_fields_equal=true"
done
reject() {
  if "$exe" "$1" "$tmp/reject" x "${@:2}"; then exit 1; fi
  [[ ! -e $tmp/reject ]]
}
reject --pillar-m --time-block 80 40
reject --pillar-m --time-block 80 32 --depth-layout
reject --bic-m --time-block 80 32
reject --pillar-s --time-block 80 32
for steps in 31 32 63 64 65 4097; do
  args=(--steps "$steps" --width-nm 203.75 117.5)
  "$exe" --pillar-m "$tmp/new" y "${args[@]}"
  "$exe" --pillar-m "$tmp/old" y "${args[@]}" --time-block 64 24
  cmp "$tmp/new" "$tmp/old"
  cmp "$tmp/new.phasor" "$tmp/old.phasor"
  echo steps="$steps" all_fields_equal=true
done
