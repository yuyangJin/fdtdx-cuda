#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/scripts/load_env.sh"
CASE="${1:-/home/jinyuyang/PACMAN_PROJECT/thuscc/HOLO/profiling/fdtd_M_full_case.bin}"
STEPS="${2:-16784}"
REPEATS="${3:-3}"
BIN="${ROOT}/build/fdtd_step_kernel"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/fdtdx_cuda_benchmark.XXXXXX")"
trap 'rmdir "${TMP_DIR}" 2>/dev/null || true' EXIT
times=()
for run in $(seq 1 "${REPEATS}"); do
  output="${TMP_DIR}/run_${run}.bin"
  raw="$(${BIN} "${CASE}" "${output}" "${STEPS}" 2>&1)"
  printf '%s\n' "${raw}" >&2
  line="$(printf '%s\n' "${raw}" | awk '/^kernel_s / {print $2}')"
  times+=("${line}")
  rm -f "${output}" "${output}.phasor"
done
mean="$(printf '%s\n' "${times[@]}" | awk '{sum += $1} END {printf "%.7f", sum/NR}')"
printf 'kernel_times_s=%s\nmean_kernel_s=%s\n' "$(IFS=/; echo "${times[*]}")" "${mean}"
