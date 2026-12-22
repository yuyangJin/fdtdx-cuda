#!/usr/bin/env bash
# Two GPUs, one task. Compare all four trajectories, including inactive components.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
[[ $SLURM_JOB_PARTITION == octave ]]
echo job="$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,uuid --format=csv,noheader | grep A100
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
exe=${FDTD_BUILD_DIR:-build}/fdtd_step_kernel
reject() {
  if "$exe" --pillar-response-s "$tmp/bad" "$@"; then exit 1; fi
  [[ ! -e $tmp/bad.json ]]
}
reject --dual-gpu --dual-gpu
reject --dual-gpu --width-nm 150
reject --no-fields --no-fields
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}" reject --dual-gpu
[[ ! -e $tmp/bad.x && ! -e $tmp/bad.y ]]
# One worker cannot write its phasor. The other must finish before returning.
mkdir "$tmp/bad.y.phasor"
reject --dual-gpu --no-fields
[[ -s $tmp/bad.x.empty.phasor ]]
for widths in "200 120" "203.75 117.5" "0 120" "400 400"; do
  read -r x y <<< "$widths"
  echo widths="$widths"
  "$exe" --pillar-response-s "$tmp/one" --width-nm "$x" "$y"
  "$exe" --pillar-response-s "$tmp/two" --width-nm "$x" "$y" --dual-gpu
  for ext in x x.empty y y.empty; do
    cmp "$tmp/one.$ext" "$tmp/two.$ext"
    cmp "$tmp/one.$ext.phasor" "$tmp/two.$ext.phasor"
  done
  cmp "$tmp/one.json" "$tmp/two.json"
  echo nine_files_identical=true
done
