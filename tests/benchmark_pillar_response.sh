#!/usr/bin/env bash
# Run the original HOLO entry point unchanged in an isolated results directory.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
[[ $SLURM_JOB_PARTITION == octave ]]
echo job="$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,uuid --format=csv,noheader | grep A100
size=${1:?s or m}
[[ $size == s || $size == m ]]
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
base=${HOLO_ROOT:-../HOLO}/solver_baseline
cp "$base"/{bench_fdtdx.py,common.py,cases.json,bic.json} "$tmp/"
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=false
time python "$tmp/bench_fdtdx.py" --case "${size^^}"
ref="$tmp/results/fdtdx_${size^^}.json"
for i in 1 2 3; do
  time "${FDTD_BUILD_DIR:-build}/fdtd_step_kernel" "--pillar-response-$size" "$tmp/sample" "${@:2}"
  python tests/check_pillar_response.py compare "$ref" "$tmp/sample"
done
