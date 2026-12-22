#!/usr/bin/env bash
# Pass the previous revision's executable as the first argument.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
[[ ${SLURM_JOB_PARTITION:-} == octave ]]
nvidia-smi --query-gpu=name --format=csv,noheader | grep A100
echo "job=$SLURM_JOB_ID"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp "${1:?previous executable required}" "$tmp/before"
cp build/fdtd_step_kernel "$tmp/after"
for family in random impulse extreme checkerboard sparse impulse_lossless; do
  prefix=tests/data/stepwise/${family}_prefix_4
  args=()
  if [[ $family == impulse_lossless ]]; then args+=(--lossless); fi
  "$tmp/after" "${prefix}_case.bin" "$tmp/out" 4 "${args[@]}" --checkpoint-prefix "$tmp/check"
  cmp "${prefix}_expected.bin" "$tmp/out"
  for step in {1..4}; do
    cmp "tests/data/stepwise/${family}_prefix_${step}_expected.bin" "$tmp/check_step_00000$step.bin"
  done
  echo "family=$family passed"
done
for size in s m; do
  for mode in before after after before before after; do
    echo "size=$size mode=$mode"
    time "$tmp/$mode" "--pillar-$size" "$tmp/out" x
    cat "$tmp/out" "$tmp/out.phasor" | cmp - "tests/data/upstream_$size.bin"
    rm "$tmp/out" "$tmp/out.phasor"
  done
done
