#!/usr/bin/env bash
set -euo pipefail

# The project's only supported GPU launch path.  Keep the partition and A100
# request here so callers do not accidentally submit GPU work to a CPU queue.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec srun -N 1 -n 1 -p octave --gres=gpu:a100:1 bash -lc \
  "cd \"${ROOT}\" && source scripts/load_env.sh && scripts/run_gpu_precision.sh"
