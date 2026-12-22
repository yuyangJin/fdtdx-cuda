#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
[[ $SLURM_JOB_PARTITION == octave ]]
nvidia-smi --query-gpu=name,uuid --format=csv,noheader | grep A100
echo job="$SLURM_JOB_ID"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
exe=${FDTD_BUILD_DIR:-build}/fdtd_step_kernel
check() {
  local size=$1 pol=$2 ref=$3
  shift 3
  echo "size=$size pol=$pol options=$*"
  time "$exe" "--pillar-$size" "$tmp/state" "$pol" "$@"
  cat "$tmp/state" "$tmp/state.phasor" | cmp - "tests/data/$ref"
  echo state_and_phasor_bitwise_equal=true
  rm "$tmp/state" "$tmp/state.phasor"
}
reject() {
  if "$exe" --pillar-m "$tmp/no" x "$@"; then
    echo "unexpected success: $*" >&2
    exit 1
  fi
  [[ ! -e $tmp/no ]]
}
reject --time-block 0 1
reject --time-block 32 16
reject --time-block 64 0
reject --time-block 128
reject --time-block 64 24 --double-buffer
reject --steps 16785
check s x upstream_s.bin --time-block 32 15
check s y upstream_s_y.bin --time-block 128 63
check xl y upstream_xl_y.bin --time-block 64 7
check m y upstream_m_y.bin
check l x segment_l_4096.bin --steps 4096 --time-block 64 24
for mode in old new new old old new; do
  opts=(--no-block-graph)
  if [[ $mode == old ]]; then opts+=(--double-buffer); fi
  check m x upstream_m.bin "${opts[@]}"
done
