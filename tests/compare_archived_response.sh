#!/usr/bin/env bash
# Diagnostic only. The November archive is from another machine and may differ.
# Use check_response_checkpoints.sh for the A100 acceptance test.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
[[ $SLURM_JOB_PARTITION == octave ]]
echo job="$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,uuid --format=csv,noheader | grep A100
size=${1:?l or xl}
[[ $size == l || $size == xl ]]
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
time build/fdtd_step_kernel "--pillar-response-$size" "$tmp/run"
for pol in x y; do
  suffix=""
  if [[ $pol == y ]]; then suffix=_y; fi
  ref="tests/data/upstream_xl$suffix.bin"
  if [[ $size == l ]]; then ref="tests/data/segment_l${suffix}_33568.bin"; fi
  cat "$tmp/run.$pol" "$tmp/run.$pol.phasor" | cmp - "$ref"
  echo "$pol pillar_state_and_phasor_equal=true"
done
python tests/check_pillar_response.py compare "${HOLO_ROOT:-../HOLO}/solver_baseline/results/fdtdx_${size^^}.json" "$tmp/run"
