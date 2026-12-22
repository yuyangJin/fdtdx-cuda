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
reject() {
  if "$exe" "--pillar-$1" "$tmp/bad" x "${@:2}"; then exit 1; fi
  [[ ! -e $tmp/bad ]]
}
reject s --empty --width-nm 0 100
reject m --width-nm 0 100 --empty
reject m --full-grid
reject s --empty --empty
reject xl --empty --empty
reject l --empty --width-nm 0 0
for size in s m; do
  for pol in x y; do
    for steps in 1 65 1025 4097; do
      echo size="$size" pol="$pol" steps="$steps"
      "$exe" "--pillar-$size" "$tmp/line" "$pol" --steps "$steps" --empty
      "$exe" "--pillar-$size" "$tmp/grid" "$pol" --steps "$steps" --width-nm 0 0
      cmp "$tmp/line" "$tmp/grid"
      cmp "$tmp/line.phasor" "$tmp/grid.phasor"
      echo state_and_phasor_match=true
    done
    "$exe" "--pillar-$size" "$tmp/fallback" "$pol" --steps 4097 --empty --full-grid
    cmp "$tmp/line" "$tmp/fallback"
    cmp "$tmp/line.phasor" "$tmp/fallback.phasor"
  done
done
