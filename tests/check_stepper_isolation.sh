#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
[[ ${SLURM_JOB_PARTITION:-} == octave ]]
nvidia-smi --query-gpu=name --format=csv,noheader | grep A100
echo "job=$SLURM_JOB_ID"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python - "$tmp" <<'PY'
import numpy as np
from pathlib import Path
import struct, sys
import os
shape = (9, 8, int(os.getenv("ISOLATION_NZ", "11")))
for i, name in enumerate(("base", "material", "boundary")):
    state = np.zeros((48, *shape), np.float32)
    state[:18] = np.random.default_rng(55).uniform(-0.1, 0.1, state[:18].shape)
    state[24:42] = 1
    state[36:39, :, :, 4:7] = 0.25 if i == 1 else 0.5
    state[[26,29], :, :, :2] = 0.5 if i == 2 else 1
    (Path(sys.argv[1])/name).write_bytes(struct.pack("3i", *shape) + state.tobytes())
PY
for name in base material boundary; do
  python tests/generate_original_fdtdx_case.py --input "$tmp/$name" --steps 3 \
    --output "$tmp/roundtrip" --expected "$tmp/$name.ref"
  cmp "$tmp/roundtrip" "$tmp/$name"
done
status=0
for mode in stream graph; do
  for other in material boundary; do
    for pair in "base $other" "$other base"; do
      read -r first second <<<"$pair"
      echo "$mode first=$first second=$second"
      "${FDTD_BUILD_DIR:-build}/stepper_isolation" "$tmp/$first" "$tmp/$second" "$tmp/one" "$tmp/two" "$mode"
      for file in one two; do
        ref=$first
        if [[ $file == two ]]; then ref=$second; fi
        if ! cmp "$tmp/$ref.ref" "$tmp/$file"; then
          python tests/compare_state.py "$tmp/$ref.ref" "$tmp/$file" || true
          status=1
        fi
      done
    done
  done
done
exit "$status"
