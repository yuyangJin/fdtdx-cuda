#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
[[ $SLURM_JOB_PARTITION == octave ]]
nvidia-smi --query-gpu=name,uuid --format=csv,noheader | grep A100
echo job="$SLURM_JOB_ID"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
case ${1:?s, m, or probe} in
  probe)
    for side in 40 80; do
      prefix=build/probe_${side}_937_257
      cp "$prefix.in" "$tmp/field.in"
      for mode in zxy g1 g3 g9 g9 g3 g1 zxy g3 zxy g9 g1; do
        build/bic_detector "$side" 937 257 "$tmp/field" "$mode"
        cmp "$tmp/field.out" "$prefix.ref"
      done
    done
    exit 0 ;;
  s) side=40; end=104900 ;;
  m) side=80; end=209800 ;;
  *) exit 2 ;;
esac
for mode in scalar grouped grouped scalar scalar grouped; do
  opts=()
  if [[ $mode == scalar ]]; then opts+=(--scalar-spectrum); fi
  echo mode="$mode"
  time build/fdtd_step_kernel "--bic-$1" "$tmp/result" x "${opts[@]}"
  cmp "$tmp/result.phasor" "tests/data/bic_${side}_bars.bin"
  if [[ -e $tmp/first ]]; then
    cmp "$tmp/first" "$tmp/result"
  else
    cp "$tmp/result" "$tmp/first"
  fi
done
python - "$tmp/result" "$side" "$end" <<'PY'
import sys
import numpy as np
path, side, end = sys.argv[1:]
with np.load(f"tests/data/bic_{side}_bars_{end}.npz") as ref, open(path,"rb") as f:
    side = int(side)
    assert tuple(np.fromfile(f,np.int32,3)) == (side,side,27*side//4)
    for key in ("E","H","psi_E","psi_H","phasor"):
        expected = ref[key]
        actual = (np.fromfile(path+".phasor",np.complex64) if key == "phasor"
                  else np.fromfile(f,np.float32,expected.size)).reshape(expected.shape)
        delta = np.abs(expected-actual)
        print(key,"array_equal",np.array_equal(expected,actual),
              "max_abs",delta.max(),"max_rel",(delta/(np.abs(expected)+1e-30)).max(),
              "nonzero",np.count_nonzero(delta))
        assert expected.tobytes() == actual.tobytes()
    assert not f.read(1)
PY
