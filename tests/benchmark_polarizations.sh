#!/usr/bin/env bash
# Compare original single-device latency, single-device CUDA and two-device CUDA.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
[[ $SLURM_JOB_PARTITION == octave ]]
echo job="$SLURM_JOB_ID" devices="${CUDA_VISIBLE_DEVICES:?}"
nvidia-smi --query-gpu=name,uuid --format=csv,noheader | grep A100
size=${1:?s or m}
[[ $size == s || $size == m ]]
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
base=${HOLO_ROOT:-../HOLO}/solver_baseline
cp "$base"/{bench_fdtdx.py,common.py,cases.json,bic.json} "$tmp/"
first=${CUDA_VISIBLE_DEVICES%%,*}
echo mode=original
time CUDA_VISIBLE_DEVICES="$first" JAX_PLATFORMS=cuda JAX_ENABLE_X64=false python "$tmp/bench_fdtdx.py" --case "${size^^}"
ref="$tmp/results/fdtdx_${size^^}.json"
exe=build/fdtd_step_kernel
for mode in single dual dual single single dual; do
  echo mode="$mode"
  if [[ $mode == single ]]; then
    time CUDA_VISIBLE_DEVICES="$first" "$exe" "--pillar-response-$size" "$tmp/$mode" --no-fields
  else
    time "$exe" "--pillar-response-$size" "$tmp/$mode" --dual-gpu --no-fields
  fi
  python tests/check_pillar_response.py compare "$ref" "$tmp/$mode"
  if [[ -f $tmp/dual.json ]]; then
    for ext in x y x.empty y.empty; do
      cmp "$tmp/single.$ext.phasor" "$tmp/dual.$ext.phasor"
    done
    cmp "$tmp/single.json" "$tmp/dual.json"
    echo five_files_identical=true
  fi
done
