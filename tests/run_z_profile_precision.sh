#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/scripts/load_env.sh"
BIN="${ROOT}/build/fdtd_step_kernel"
CASE="${FDTD_M_CASE:-/home/jinyuyang/PACMAN_PROJECT/thuscc/HOLO/profiling/fdtd_M_full_case.bin}"
STEPS="${FDTD_Z_PROFILE_STEPS:-128}"
if [[ ! -x "${BIN}" ]]; then
  echo "run_z_profile_precision: build/fdtd_step_kernel is missing" >&2
  exit 2
fi
if [[ ! -f "${CASE}" ]]; then
  echo "run_z_profile_precision: M case not found at ${CASE}" >&2
  exit 2
fi
tmp="$(mktemp -d "${TMPDIR:-/tmp}/fdtdx_z_profile.XXXXXX")"
trap 'rm -rf "${tmp}"' EXIT
"${BIN}" "${CASE}" "${tmp}/normal.bin" "${STEPS}" >/dev/null
"${BIN}" "${CASE}" "${tmp}/z_profile.bin" "${STEPS}" --z-profile >/dev/null
cmp "${tmp}/normal.bin" "${tmp}/z_profile.bin"
echo "z_profile_bitwise_equal=true steps=${STEPS} case=${CASE}"

set +e
"${BIN}" "${ROOT}/tests/data/random_17x13x23_s16_case.bin" "${tmp}/reject.bin" 1 --z-profile >/dev/null 2>"${tmp}/reject.log"
status=$?
set -e
if [[ ${status} -eq 0 ]] || ! grep -q 'not x/y separable\|requires zero/one' "${tmp}/reject.log"; then
  echo "run_z_profile_precision: non-separable case was not rejected" >&2
  cat "${tmp}/reject.log" >&2
  exit 1
fi
echo "z_profile_guard_passed=true"
