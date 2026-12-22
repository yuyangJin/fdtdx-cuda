"""Check the full material volumes of the tilted-bar HOLO structure."""
import subprocess
import tempfile

from original_m import S, LAY, build, jax, jnp, np, root
from common import BIC, bic_fraction
from check_pillar_widths import check


def run(side):
    bars = BIC["structure"]
    # Only material inputs matter here. Use the original fdtdx volume,
    # substrate and PML extension, with the same inverse mixing as HOLO.
    saved = S.copy()
    try:
        S.update(pillar_height_nm=bars["height_nm"], n_pillar=bars["n_bar"],
                 k_pillar=0., n_substrate=bars["n_substrate"], period_nm=bars["period_nm"])
        for key in ("pml", "air_above_pillar", "substrate_below_pillar"):
            assert LAY[key] == BIC["fdtd_layout_nm"][key]
        construct, arrays, _, _ = build(400/side, 1, "x", material_probe=True)
    finally:
        S.update(saved)
    construct = jax.jit(construct)
    cases = [(12, 140, 320), (12, 0, 320), (0, 140, 320), (-12, 140, 320),
             (30, 180, 300), (45, 250, 280), (90, 120, 200), (0, 141.25, 318.75)]
    request = "".join(f"{side} {a} {w} {h}\n" for a, w, h in cases)
    with tempfile.TemporaryFile() as f:
        subprocess.run([root/"build/bic_material"], input=request.encode(), stdout=f, check=True)
        f.seek(0)
        for tilt, width, length in cases:
            saved = bars.copy()
            try:
                bars.update(tilt_deg=tilt, bar_w_nm=width, bar_L_nm=length)
                mask = bic_fraction(side)
            finally:
                bars.update(saved)
            ref = np.asarray(construct(arrays, jnp.asarray(mask)))[0]
            assert ref.shape == (side, side, 27*side//4)
            for layout in ("xyz", "zxy"):
                actual = np.fromfile(f, np.float32, ref.size).reshape(ref.shape)
                check(f"{side=} {tilt=} {width=} {layout=}", ref, actual)
        assert not f.read(1)


if __name__ == "__main__":
    for side in (40, 80):
        run(side)
