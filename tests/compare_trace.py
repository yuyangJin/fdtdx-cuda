"""Compare compact per-cell traces emitted by the CUDA diagnostic option."""
from __future__ import annotations

import argparse
import struct

import numpy as np


def read_trace(path):
    raw = open(path, "rb").read()
    if len(raw) < 28:
        raise ValueError(f"trace is shorter than its header: {path}")
    nx, ny, nz, steps, i, j, k = struct.unpack_from("7i", raw)
    count = steps * 18
    values = np.frombuffer(raw, dtype=np.float32, count=count, offset=28).copy()
    if values.size != count or len(raw) != 28 + count * 4:
        raise ValueError(f"trace payload size does not match metadata: {path}")
    return (nx, ny, nz, steps, i, j, k), values


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("expected")
    ap.add_argument("actual")
    args = ap.parse_args()
    meta_a, a = read_trace(args.expected)
    meta_b, b = read_trace(args.actual)
    if meta_a != meta_b:
        raise SystemExit(f"trace metadata mismatch {meta_a} != {meta_b}")
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    equal = np.array_equal(a, b)
    print(f"trace_array_equal={equal} max_abs={d.max():.9g} nonzero={np.count_nonzero(a != b)}")
    if not equal:
        raise SystemExit("trace comparison failed")


if __name__ == "__main__":
    main()
