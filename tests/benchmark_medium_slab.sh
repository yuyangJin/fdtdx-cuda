#!/usr/bin/env bash
# Argument: executable from #76, compiled with the same flags as this revision.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
[[ $SLURM_JOB_PARTITION == octave ]]
echo job="$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,uuid --format=csv,noheader | grep A100
baseline=${1:?path to the previous executable}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for mode in old new new old old new; do
  echo mode="$mode"
  exe=build/fdtd_step_kernel
  if [[ $mode == old ]]; then exe=$baseline; fi
  time "$exe" --pillar-response-m "$tmp/$mode" --no-fields
  if [[ -f $tmp/new.json ]]; then
    for ext in x x.empty y y.empty; do
      cmp "$tmp/old.$ext.phasor" "$tmp/new.$ext.phasor"
    done
    cmp "$tmp/old.json" "$tmp/new.json"
    echo five_files_identical=true
  fi
done
