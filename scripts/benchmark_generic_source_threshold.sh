#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/scripts/load_env.sh"
if [[ "${SLURM_JOB_PARTITION:-}" != "octave" ]]; then
  echo "benchmark_generic_source_threshold: submit this benchmark in octave" >&2
  exit 2
fi
if ! nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | grep -q A100; then
  echo "benchmark_generic_source_threshold: expected A100" >&2
  exit 2
fi

BIN="${FDTD_CUDA_BIN:-${ROOT}/build-a100/fdtd_step_kernel}"
CASE="${FDTD_SOURCE_CASE:-/home/jinyuyang/PACMAN_PROJECT/thuscc/HOLO/profiling/fdtd_M_full_case.bin}"
SOURCE_128="${FDTD_SOURCE_128:-/home/jinyuyang/PACMAN_PROJECT/thuscc/HOLO/profiling/fdtd_M_orig128_source.bin}"
SOURCE_LONG="${FDTD_SOURCE_LONG:-/home/jinyuyang/PACMAN_PROJECT/thuscc/HOLO/profiling/fdtd_M_full_source.bin}"
read -r -a STEPS_LIST <<< "${FDTD_SOURCE_STEPS:-128 512 4096}"
WORK="${ROOT}/build/generic-source-threshold.$$"
mkdir -p "${WORK}"
trap 'rm -rf "${WORK}"' EXIT

for steps in "${STEPS_LIST[@]}"; do
  if (( steps <= 128 )); then source_file="${SOURCE_128}"; else source_file="${SOURCE_LONG}"; fi
  [[ -f "${CASE}" && -f "${source_file}" ]] || {
    echo "missing case or source for steps=${steps}" >&2
    exit 2
  }
  for mode in default auto; do
    output="${WORK}/${mode}-${steps}.bin"
    if [[ "${mode}" == auto ]]; then option=(--generic-time-block auto); else option=(); fi
    /usr/bin/time -f "wall_s=%e" "${BIN}" "${CASE}" "${output}" "${steps}" \
      "${source_file}" "${option[@]}" 2>"${WORK}/${mode}-${steps}.log"
    printf 'source_threshold mode=%s steps=%s ' "${mode}" "${steps}"
    grep -E 'generic_time_block=auto|kernel_s|case_read_s|device_setup_s|state_write_s|wall_s' \
      "${WORK}/${mode}-${steps}.log" | tr '\n' ' '
    printf '\n'
  done
  cmp "${WORK}/default-${steps}.bin" "${WORK}/auto-${steps}.bin"
  echo "source_threshold bytes_equal=true steps=${steps}"
done
