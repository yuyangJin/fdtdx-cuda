#!/usr/bin/env bash
# Compare a native prefix or the complete L run to its upstream checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
[[ ${SLURM_JOB_PARTITION:-} == octave ]]
nvidia-smi --query-gpu=name --format=csv,noheader | grep A100
echo "job=$SLURM_JOB_ID"
pol=${1:?x or y}
steps=${2:-33568}
suffix=""
if [[ $pol == y ]]; then suffix=_y; fi
ref="${FDTD_REF_DIR:-tests/data}/segment_l${suffix}_${steps}.bin"
[[ -f $ref ]] || { echo "missing $ref" >&2; exit 1; }
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
args=()
if [[ $steps != 33568 ]]; then args+=(--steps "$steps"); fi
time "${FDTD_BUILD_DIR:-build}/fdtd_step_kernel" --pillar-l "$tmp/state" "$pol" "${args[@]}" "${@:3}"
[[ $(stat -c %s "$tmp/state") == 2211840012 && $(stat -c %s "$ref") == 2211840028 ]]
cmp -n 2211840012 "$tmp/state" "$ref"
echo "state_bitwise_equal=true"
tail -c 16 "$ref" | cmp - "$tmp/state.phasor"
echo "phasor_bitwise_equal=true"
