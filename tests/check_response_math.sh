#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/load_env.sh
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
g++ -std=c++17 -Iinclude -O3 -ffp-contract=off tests/pillar_response.cpp -o "$tmp/math"
python tests/check_response_math.py "$tmp/math"
for args in 'bad' '--width-nm 400.1 120' '--width-nm 100 nan' '--width-nm 10'; do
  read -ra options <<<"$args"
  if build/fdtd_step_kernel --pillar-response-s "$tmp/bad" "${options[@]}"; then exit 1; fi
  if compgen -G "$tmp/bad.*" >/dev/null; then exit 1; fi
done
