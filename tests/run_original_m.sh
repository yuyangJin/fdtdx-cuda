#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
[[ ${SLURM_JOB_PARTITION:-} == octave ]]
nvidia-smi --query-gpu=name --format=csv,noheader | grep A100
echo "job=$SLURM_JOB_ID"
base=${HOLO_ROOT:-../HOLO}/profiling/fdtd_M_full
ref=tests/data/upstream_m.bin
pol=${FDTD_POL:-x}
case "$pol" in x) ;; y) ref=tests/data/upstream_m_y.bin ;; *) exit 2 ;; esac
if [[ ${1:-} != --reuse ]]; then
  FDTD_SIZE=m python -u tests/original_m.py
  python -u tests/probe_upstream_cpml.py
fi
sha256sum "$ref"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
time build/fdtd_step_kernel tests/data/direct_cpml.bin "$tmp/state" 16784 \
  "$pol" --gaussian-plane 437 5e-9 633e-9 0.2 0.874773204 "${base}_detector.bin" --plane-detector --detector-clock 9.532874347655028e-18 2.97575306e15 --material-first
status=0
python tests/compare_state.py "$ref" "$tmp/state" || status=1
python - "$ref" "$tmp/state.phasor" <<'PY' || status=1
import sys
import numpy as np
from pathlib import Path
ref, out = map(Path, sys.argv[1:])
assert ref.stat().st_size == 12 + 80*80*600*18*4 + 16
a = np.fromfile(ref, np.complex64, offset=ref.stat().st_size - 16)
b = np.fromfile(out, np.complex64)
assert a.shape == b.shape == (2,)
print("reference", a, "CUDA", b)
d = np.abs(a - b)
print("phasor array_equal", np.array_equal(a,b), "max_abs", d.max(),
      "max_rel", (d / (np.abs(a) + 1e-30)).max(), "nonzero", np.count_nonzero(a != b))
raise SystemExit(int(a.tobytes() != b.tobytes()))
PY
cmp -n 276480012 "$ref" "$tmp/state" || status=1
exit "$status"
