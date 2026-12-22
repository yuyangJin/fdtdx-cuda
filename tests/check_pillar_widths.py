"""Compare non-grid-aligned rectangles with the HOLO mask and upstream solver."""
import argparse
import struct
import subprocess
import tempfile
import time
from pathlib import Path

from original_m import S, build, jax, jnp, np, pillar_fraction, root


def check(label, ref, actual):
    assert ref.shape == actual.shape and ref.dtype == actual.dtype
    delta = np.abs(ref - actual)
    print(label, "array_equal", np.array_equal(ref, actual), "max_abs", delta.max(),
          "max_rel", (delta/(np.abs(ref)+1.e-30)).max(), "nonzero", np.count_nonzero(delta))
    assert ref.tobytes() == actual.tobytes()


def run(size, pol):
    dx, side, nz = {"s": (10, 40, 300), "m": (5, 80, 600)}[size]
    simulate, arrays, _, config = build(dx, 1, pol)
    cases = [(203.75, 117.5), (0, 120), (400, 400), (201.249999, 118.75)]
    if size == "m":
        cases = [(203.75, 117.5)]
    original = S["pillar_wx_nm"], S["pillar_wy_nm"]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)/"state"
        for x, y in cases:
            # Only vary the HOLO input geometry, never fdtdx or its compiled routines.
            try:
                S["pillar_wx_nm"], S["pillar_wy_nm"] = x, y
                mask = pillar_fraction(side, 8)
            finally:
                S["pillar_wx_nm"], S["pillar_wy_nm"] = original
            print("size", size, "pol", pol, "steps", config.time_steps_total,
                  "width_nm", x, y, "coverage", np.unique(mask))
            if (x,y) == cases[0]:
                start = time.perf_counter()
                fn = jax.jit(simulate).lower(arrays, jnp.asarray(mask)).compile()
                print("compile_s", time.perf_counter()-start)
            start = time.perf_counter()
            result = jax.block_until_ready(fn(arrays, jnp.asarray(mask)))
            print("upstream_execution_s", time.perf_counter()-start)
            start = time.perf_counter()
            subprocess.run([root/"build/fdtd_step_kernel", "--pillar-"+size, out, pol,
                            "--width-nm", str(x), str(y)], check=True)
            print("cuda_process_s", time.perf_counter()-start)
            with out.open("rb") as f:
                assert struct.unpack("3i", f.read(12)) == (side, side, nz)
                for label, field in zip(("E", "H", "psi_E", "psi_H"), result[:4], strict=True):
                    ref = np.asarray(field)
                    check(label, ref, np.fromfile(f, np.float32, ref.size).reshape(ref.shape))
                assert not f.read(1)
            check("phasor", np.asarray(result[-1]).reshape(2), np.fromfile(str(out)+".phasor", np.complex64))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("size", choices=["s", "m"])
    parser.add_argument("pol", choices=["x", "y"])
    args = parser.parse_args()
    run(args.size, args.pol)
