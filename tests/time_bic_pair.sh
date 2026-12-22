#!/usr/bin/env bash
# Time both independent simulations and the transmission CSV in a single scope.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
[[ $SLURM_JOB_PARTITION == octave ]]
nvidia-smi --query-gpu=name,uuid --format=csv,noheader | grep A100
echo job="$SLURM_JOB_ID"
case ${1:?s or m} in
  s) side=40 ;;
  m) side=80 ;;
  *) exit 2 ;;
esac
size=$1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
run_pair() {
  build/fdtd_step_kernel "--bic-$size" "$tmp/empty" x --empty
  build/fdtd_step_kernel "--bic-$size" "$tmp/bars" x
  build/bic_transmission "$tmp/bars.phasor" "$tmp/empty.phasor" x "$tmp/out.csv"
}
time run_pair
for name in empty bars; do
  cmp "$tmp/$name.phasor" "tests/data/bic_${side}_$name.bin"
done
cmp "$tmp/out.csv" "docs/data/bic_$size.csv"
echo "spectra_and_transmission_bitwise_equal=true"
