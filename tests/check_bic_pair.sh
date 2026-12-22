#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
[[ $SLURM_JOB_PARTITION == octave ]]
nvidia-smi --query-gpu=name,uuid --format=csv,noheader | grep A100
echo job="$SLURM_JOB_ID"
size=${1:?s or m}
case $size in
  s) side=40; modes=(old new new old old new) ;;
  m) side=80; modes=(old new) ;;
  *) exit 2 ;;
esac
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
exe=build/fdtd_step_kernel
reject() {
  if "$exe" "--bic-pair-$size" "$tmp/bad" "$@"; then exit 1; fi
  ! compgen -G "$tmp/bad.*" >/dev/null || exit 1
}
reject z
reject x --tilt-deg nan
reject y --empty
reject x --tilt-deg
old() {
  "$exe" "--bic-$size" "$tmp/old.empty" "$pol" --empty
  "$exe" "--bic-$size" "$tmp/old.bars" "$pol" "${options[@]}"
  build/bic_transmission "$tmp/old.bars.phasor" "$tmp/old.empty.phasor" "$pol" "$tmp/old.csv"
}
new() {
  "$exe" "--bic-pair-$size" "$tmp/new" "$pol" "${options[@]}"
}
check() {
  for suffix in empty bars empty.phasor bars.phasor csv; do
    cmp "$tmp/old.$suffix" "$tmp/new.$suffix"
  done
  echo all_five_files_match=true
}
pol=x
options=()
for mode in "${modes[@]}"; do
  echo mode="$mode"
  time "$mode"
  for name in empty bars; do
    cmp "$tmp/$mode.$name.phasor" "tests/data/bic_${side}_$name.bin"
  done
  cmp "$tmp/$mode.csv" "docs/data/bic_$size.csv"
  if [[ -e "$tmp/new.csv" ]]; then check; fi
done
python - "$tmp/new" "$side" <<'PY'
import sys
from pathlib import Path
import numpy as np
prefix, side = sys.argv[1], int(sys.argv[2])
steps = {40:104900,80:209800}[side]
for name in ("bars", "empty"):
    if name == "empty" and side == 40:
        continue  # S empty has a spectrum fixture only.
    with np.load(f"tests/data/bic_{side}_{name}_{steps}.npz") as ref:
        with open(prefix+"."+name,"rb") as f:
            assert tuple(np.fromfile(f,np.int32,3)) == (side,side,27*side//4)
            for key in ("E","H","psi_E","psi_H"):
                expected = ref[key]
                actual = np.fromfile(f,np.float32,expected.size).reshape(expected.shape)
                delta = np.abs(expected-actual)
                print(name,key,"array_equal",np.array_equal(expected,actual),
                      "max_abs",delta.max(),"max_rel",(delta/(np.abs(expected)+1e-30)).max(),
                      "nonzero",np.count_nonzero(delta))
                assert expected.tobytes() == actual.tobytes()
            assert not f.read(1)
        assert ref["phasor"].tobytes() == Path(prefix+"."+name+".phasor").read_bytes()
PY
if [[ $size == s ]]; then
  pol=y
  options=(--tilt-deg -9.5)
  old
  new
  check
fi
