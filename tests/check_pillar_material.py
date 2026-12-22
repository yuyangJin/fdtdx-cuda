"""Compare only the two interfaces against the original material construction."""
import subprocess
import tempfile
from pathlib import Path

from check_pillar_widths import S, build, check, jax, jnp, np, pillar_fraction, root


def interfaces(side):
    construct, arrays, _, _ = build(400/side, 1, "x", material_probe=True)

    @jax.jit
    def slices(arr, mask):
        inv = construct(arr, mask)[0]
        nz = inv.shape[-1]
        return jnp.stack([inv[..., z-1:z+1] for z in (2*nz//5, 3*nz//5)])

    edge = 200 + 400/(8*side)
    widths = [np.nextafter(edge, 0), edge, np.nextafter(edge, 400)]
    cases = [(x, y) for x in widths for y in widths]
    cases += [(0, 120), (400, 400), (200, 120)]
    cases.extend(np.random.default_rng(side).uniform(0, 400, size=(20, 2)))
    request = "".join(f"{side} {x:.17g} {y:.17g}\n" for x, y in cases)
    raw = subprocess.check_output([root/"build/pillar_material"], input=request.encode())
    actual = np.frombuffer(raw, np.float32).reshape(len(cases), 2, side, side, 2)
    original = S["pillar_wx_nm"], S["pillar_wy_nm"]
    expected = []
    try:
        for x, y in cases:
            S["pillar_wx_nm"], S["pillar_wy_nm"] = x, y
            expected.append(np.asarray(slices(arrays, jnp.asarray(pillar_fraction(side, 8)))))
    finally:
        S["pillar_wx_nm"], S["pillar_wy_nm"] = original
    check(f"side={side} cases={len(cases)}", np.stack(expected), actual)


def invalid():
    cases = [["-1", "2"], ["0", "401"], ["", "2"], ["nan", "2"], ["0", "inf"],
             ["1nm", "2"], ["1"], [], ["2", "3", "--width-nm", "1", "1"]]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)/"state"
        for args in cases:
            result = subprocess.run([root/"build/fdtd_step_kernel", "--pillar-s", out,
                                     "x", "--width-nm", *args], capture_output=True)
            assert result.returncode == 1 and b"usage:" in result.stderr and not out.exists(), args
    print("rejected", len(cases))


if __name__ == "__main__":
    invalid()
    for n in (40, 80, 160):
        interfaces(n)
