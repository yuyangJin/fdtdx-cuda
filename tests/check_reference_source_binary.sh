#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/scripts/load_env.sh"
PY="${CONDA_PREFIX}/bin/python"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/fdtdx-reference-source.XXXXXX")"
trap 'rm -rf "${tmp}"' EXIT
"${ROOT}/build/fdtd_case_generator" "${tmp}/case.bin" 7 6 8 \
  --pml-width 2 --source "${tmp}/source.bin" --source-steps 3 --source-z 2 >/dev/null
"${PY}" "${ROOT}/tests/generate_original_fdtdx_case.py" \
  --input "${tmp}/case.bin" --source "${tmp}/source.bin" --steps 3 \
  --output "${tmp}/roundtrip.bin" --expected "${tmp}/expected.bin" >/dev/null
cmp "${tmp}/case.bin" "${tmp}/roundtrip.bin"
echo "unmodified_fdtdx_binary_source_reference_passed=true shape=7x6x8 steps=3"
