#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
[[ $SLURM_JOB_PARTITION == octave ]]
echo job="$SLURM_JOB_ID"
nvidia-smi --query-gpu=name --format=csv,noheader | grep A100
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
nvcc -O3 --fmad=false -arch=sm_80 -Iinclude -Isrc/cuda tests/time_block_region.cu -o "$tmp/run"
for seed in 57 157 60 160 61 161 68 168; do
  opts=()
  if [[ $seed == *60 ]]; then opts+=(planes); fi
  if [[ $seed == *61 ]]; then opts+=(large); fi
  if [[ $seed == *68 ]]; then opts+=(small); fi
  python - "$tmp/input" "$seed" "${opts[@]}" <<'PY'
import struct, sys
import numpy as np
shape = {"small": (8,40,97), "large": (8,160,97), "planes": (8,80,97), "depth": (9,8,97)}[sys.argv[3] if sys.argv[3:] else "depth"]
print("shape", shape, "seed", sys.argv[2])
rng = np.random.default_rng(int(sys.argv[2]))
data = np.zeros((48,*shape),np.float32)
data[:6] = rng.normal(size=data[:6].shape)
data[24:42] = 1
# Exercise both the z endpoints and the dependency across the cuts.
for k in [0,1,20,21,22,23,24,25,28,29,30,31,32,33,46,47,48,62,63,64,71,72,95,96]:
    data[[20,23],:,:,k] = -0.5
    data[[26,29],:,:,k] = 0.5
    data[[7,8,13,14],:,:,k] = rng.normal(size=(4,*shape[:2]))
with open(sys.argv[1],"wb") as out:
    out.write(struct.pack("3i",*shape))
    data.tofile(out)
PY
  python tests/generate_original_fdtdx_case.py --input "$tmp/input" --steps 3 \
    --output "$tmp/replay" --expected "$tmp/ref"
  "$tmp/run" "$tmp/input" "$tmp/out" "${opts[@]}"
  python tests/compare_state.py "$tmp/ref" "$tmp/out"
  cmp "$tmp/ref" "$tmp/out"
done
