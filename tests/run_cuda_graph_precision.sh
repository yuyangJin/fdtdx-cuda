#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/scripts/load_env.sh"
BIN="${ROOT}/build/fdtd_step_kernel"
DATA="${ROOT}/tests/data"

if [[ "${SLURM_JOB_PARTITION:-}" != "octave" ]]; then
  echo "run_cuda_graph_precision: expected Slurm partition octave, got ${SLURM_JOB_PARTITION:-unset}" >&2
  exit 2
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "run_cuda_graph_precision: nvidia-smi is required on an A100 node" >&2
  exit 2
fi
gpu_name="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | sed 's/[[:space:]]*$//')"
if [[ "${gpu_name}" != *"A100"* ]]; then
  echo "run_cuda_graph_precision: expected an NVIDIA A100, got ${gpu_name}" >&2
  exit 2
fi
if [[ ! -x "${BIN}" ]]; then
  echo "run_cuda_graph_precision: build/fdtd_step_kernel is missing" >&2
  exit 2
fi

tmp="$(mktemp -d "${TMPDIR:-/tmp}/fdtdx_cuda_graph_precision.XXXXXX")"
trap 'rm -rf "${tmp}"' EXIT

# Odd steps exercise the two-step graph followed by the one-step tail and catch
# stale host-side buffer pointers after the tail launch.
CASE="${DATA}/random_17x13x23_s16_case.bin"
"${BIN}" "${CASE}" "${tmp}/odd_base.bin" 7 --no-z-profile >/dev/null
"${BIN}" "${CASE}" "${tmp}/odd_graph.bin" 7 --no-z-profile --cuda-graph >/dev/null
cmp "${tmp}/odd_base.bin" "${tmp}/odd_graph.bin"
echo "odd_steps_bitwise_equal=true steps=7"

# The full M case exercises the optimized z-profile and material-ID path while
# comparing the graph and ordinary launch schedules at a short prefix.
M_CASE="${FDTD_M_CASE:-/home/jinyuyang/PACMAN_PROJECT/thuscc/HOLO/profiling/fdtd_M_full_case.bin}"
if [[ ! -f "${M_CASE}" ]]; then
  M_CASE="${DATA}/case_jax_coeff.bin"
fi
"${BIN}" "${M_CASE}" "${tmp}/m_base.bin" 128 >/dev/null
"${BIN}" "${M_CASE}" "${tmp}/m_graph.bin" 128 --cuda-graph >/dev/null
cmp "${tmp}/m_base.bin" "${tmp}/m_graph.bin"
echo "m_case_bitwise_equal=true steps=128"

# Graph mode deliberately excludes time-dependent side paths.
set +e
"${BIN}" "${DATA}/cpp_source_cpml_7x6x8_s3_case.bin" "${tmp}/reject.bin" 3 --cuda-graph \
  "${DATA}/cpp_source_cpml_7x6x8_s3_source.bin" >"${tmp}/reject.log" 2>&1
status=$?
set -e
if [[ ${status} -eq 0 ]] || ! grep -q 'requires no source' "${tmp}/reject.log"; then
  echo "run_cuda_graph_precision: source guard failed" >&2
  cat "${tmp}/reject.log" >&2
  exit 1
fi
echo "source_guard_passed=true"
