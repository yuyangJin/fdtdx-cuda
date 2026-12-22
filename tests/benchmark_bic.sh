#!/usr/bin/env bash
# Complete paired S simulation on one A100. Include loading, the two
# geometries, and transmission export. Compare outside the timing region.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
[[ $SLURM_JOB_PARTITION == octave ]]
nvidia-smi --query-gpu=name,uuid --format=csv,noheader | grep A100
echo job="$SLURM_JOB_ID"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export PYTHONPATH="$PWD/tests${PYTHONPATH:+:$PYTHONPATH}"
time python -u - "$tmp" <<'PY'
import sys, time
from pathlib import Path
from original_bic import holo_build, bic_fraction, bic_wavelengths, jax, jnp, np
out = Path(sys.argv[1])
fn, arrays, n, grid, compile_s = holo_build(10.)
print("grid", grid, "compile_s", compile_s)
mask = jnp.asarray(bic_fraction(n))
spectra = []
for case, m in (("empty",jnp.zeros_like(mask)),("bars",mask)):
    start = time.perf_counter()
    ph = np.asarray(jax.block_until_ready(fn(arrays,m)))
    print(case, "upstream_execution_s", time.perf_counter()-start)
    ph.tofile(out/f"{case}.ref")
    spectra.append(ph[:,0])
transmission = np.abs(spectra[1]/spectra[0])**2
np.savetxt(out/"ref.csv", np.column_stack([bic_wavelengths(),transmission]),
           fmt=["%.1f","%.9g"],delimiter=",",header="wavelength_nm,T_rel",comments="")
PY
run_cuda() {
  if [[ ${BIC_PAIR:-0} == 1 ]]; then
    build/fdtd_step_kernel --bic-pair-s "$tmp/run" x
    return
  fi
  build/fdtd_step_kernel --bic-s "$tmp/empty" x --empty
  build/fdtd_step_kernel --bic-s "$tmp/bars" x
  build/bic_transmission "$tmp/bars.phasor" "$tmp/empty.phasor" x "$tmp/out.csv"
}
for round in 1 2 3; do
  echo "cuda=$round"
  time run_cuda
  if [[ ${BIC_PAIR:-0} == 1 ]]; then
    for name in empty bars; do
      mv "$tmp/run.$name" "$tmp/$name"
      mv "$tmp/run.$name.phasor" "$tmp/$name.phasor"
    done
    mv "$tmp/run.csv" "$tmp/out.csv"
  fi
  for name in empty bars; do
    cmp "$tmp/$name.phasor" "$tmp/$name.ref"
    rm "$tmp/$name" "$tmp/$name.phasor"
  done
  cmp "$tmp/ref.csv" "$tmp/out.csv"
  echo "spectra_and_transmission_bitwise_equal=true"
done
