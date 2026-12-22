#!/usr/bin/env bash
# All four checkpoints must come from the same upstream installation/device.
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
time "${FDTD_BUILD_DIR:-build}/fdtd_step_kernel" "--pillar-response-$size" "$tmp/run" "${@:2}"
for pol in x y; do
  suffix=""
  if [[ $pol == y ]]; then suffix=_y; fi
  ref="upstream_xl$suffix.bin"
  if [[ $size == l ]]; then ref="segment_l${suffix}_33568.bin"; fi
  for mode in pillar empty; do
    src="tests/data/$ref"
    out="$tmp/run.$pol"
    if [[ $mode == empty ]]; then src="tests/data/empty/$ref"; out+=.empty; fi
    cat "$out" "$out.phasor" | cmp - "$src"
    echo "$pol $mode state_and_phasor_equal=true"
    tail -c16 "$src" > "$out.ref"
  done
done
PYTHONPATH=tests python - "$tmp/run" <<'PY'
from check_pillar_response import compare, metrics, np, sys
base = sys.argv[1]
ref = {}
for i,pol in enumerate("xy"):
    a,b = [np.fromfile(base+"."+pol+end,np.complex64) for end in (".ref",".empty.ref")]
    ref[pol] = metrics(a,b,i)
compare(ref,base)
PY
