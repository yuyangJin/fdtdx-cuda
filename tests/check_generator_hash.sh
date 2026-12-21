#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${ROOT}/build/fdtd_case_generator"
if [[ ! -x "${BIN}" ]]; then
  echo "check_generator_hash: build/fdtd_case_generator is missing" >&2
  exit 2
fi
tmp="$(mktemp -d "${TMPDIR:-/tmp}/fdtdx_generator_hash.XXXXXX")"
trap 'rm -rf "${tmp}"' EXIT
"${BIN}" "${tmp}/case.bin" 7 6 8 --pattern random --seed 19 --pml-width 2 \
  --source "${tmp}/source.bin" --source-steps 8 --source-z 2 \
  --source-waveform gaussian --source-component Ey --source-profile uniform \
  --source-amplitude 0.75 --source-center 3 --source-width 1.2 \
  --detector "${tmp}/detector.bin" --detector-steps 8 --monitor-z 2 >/dev/null
expected=(
  'e4dfe9ea47e920e0272de7a4475b3452b5c5d2a1fff88484eca9c62e9334f41b  case.bin'
  '8143270116e69be06b0c27c79ed7e069e26e59e7a25b6647ded66f570089e82b  source.bin'
  '05d7dd9eae5ba1b8ce9e136fe2002298d15958a32098b7fe2f19f652d7acfbcb  detector.bin'
)
actual="$(cd "${tmp}" && sha256sum case.bin source.bin detector.bin)"
expected_text="$(printf '%s\n' "${expected[@]}")"
if [[ "${actual}" != "${expected_text}" ]]; then
  echo "generator binary hash changed" >&2
  diff -u <(printf '%s\n' "${expected_text}") <(printf '%s\n' "${actual}") >&2 || true
  exit 1
fi
echo "generator_hash_regression_passed=true"
