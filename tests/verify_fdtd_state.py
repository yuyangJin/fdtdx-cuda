"""Compare a CUDA fdtd_step output against the exported fdtdx reference."""
import argparse
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--expected", default="profiling/fdtd_actual_expected.bin")
ap.add_argument("--actual", default="profiling/fdtd_actual_cuda.bin")
args = ap.parse_args()

def read(path):
    with Path(path).open("rb") as f:
        h = np.fromfile(f, count=3, dtype=np.int32)
        n = int(np.prod(h))
        if h.size != 3:
            raise ValueError(f"invalid header in {path}")
        fields = [np.fromfile(f, count=k * n, dtype=np.float32) for k in (3, 3, 6, 6)]
    return h, fields

h0, ref = read(args.expected)
h1, got = read(args.actual)
if not np.array_equal(h0, h1):
    raise SystemExit(f"shape mismatch {h0} vs {h1}")
for name, a, b in zip(("E", "H", "psi_E", "psi_H"), ref, got):
    d = a - b
    print(name, "array_equal=", np.array_equal(a, b),
          "max_abs=", float(np.max(np.abs(d))),
          "nonzero=", int(np.count_nonzero(d)))
