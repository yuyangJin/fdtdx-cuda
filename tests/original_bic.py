"""HOLO quasi-BIC inputs and unmodified fdtdx reference."""
import argparse
import time

from original_m import LAY, S, build, jax, jnp, np, root
from common import BIC, bic_fraction, bic_wavelengths
from bench_bic_fdtdx import build as holo_build


def context(side, pol="x", **kwargs):
    b = BIC["structure"]
    saved, layout = S.copy(), LAY.copy()
    try:
        S.update(pillar_height_nm=b["height_nm"], n_pillar=b["n_bar"],
                 k_pillar=0., n_substrate=b["n_substrate"], period_nm=b["period_nm"],
                 wavelength_nm=b["wavelength_center_nm"])
        LAY.update(BIC["fdtd_layout_nm"])
        return build(400/side, 1, pol, wavelengths_nm=bic_wavelengths(), **kwargs)
    finally:
        S.update(saved)
        LAY.update(layout)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("side", type=int, choices=(40, 80))
    parser.add_argument("case", choices=("bars", "empty", "both"))
    args = parser.parse_args()
    fn, arrays, n, grid, compile_s = holo_build(400/args.side)
    print(grid, "compile_s", compile_s)
    for name in ("empty", "bars"):
        if args.case not in ("both", name):
            continue
        mask = jnp.asarray(bic_fraction(n) if name == "bars" else np.zeros((n,n), np.float32))
        mask.block_until_ready()
        start = time.perf_counter()
        out = np.asarray(jax.block_until_ready(fn(arrays, mask)))
        print(name, "run_s", time.perf_counter()-start, out.shape, out.dtype, out[170])
        assert out.shape == (351, 2) and out.dtype == np.complex64 and np.isfinite(out).all()
        out.tofile(root/f"tests/data/bic_{n}_{name}.bin")
