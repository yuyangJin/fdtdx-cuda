"""Compare CUDA state output against an original-fdtdx reference."""
import argparse, struct
import numpy as np

def read_state(path):
    raw = open(path, "rb").read()
    nx, ny, nz = struct.unpack_from("3i", raw, 0)
    n = nx * ny * nz
    off = 12
    out = {}
    for name, count in (("E", 3), ("H", 3), ("psi_E", 6), ("psi_H", 6)):
        size = count * n
        out[name] = np.frombuffer(raw, dtype=np.float32, count=size, offset=off).copy()
        off += size * 4
    return (nx, ny, nz), out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("expected")
    ap.add_argument("actual")
    args = ap.parse_args()
    shape_a, a = read_state(args.expected)
    shape_b, b = read_state(args.actual)
    if shape_a != shape_b:
        raise SystemExit(f"shape mismatch {shape_a} != {shape_b}")
    all_equal = True
    for name in a:
        d = np.abs(a[name] - b[name])
        rel = d / (np.abs(a[name]) + np.float32(1e-30))
        equal = np.array_equal(a[name], b[name])
        all_equal = all_equal and equal
        print(f"{name} array_equal={equal} "
              f"max_abs={d.max():.9g} max_rel={rel.max():.9g} "
              f"nonzero={np.count_nonzero(a[name] != b[name])}")
    if not all_equal:
        raise SystemExit("state comparison failed: at least one array differs")

if __name__ == "__main__":
    main()
