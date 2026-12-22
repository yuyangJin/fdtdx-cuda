"""Compare short BIC runs, including all field components and the spectrum."""
import struct
import subprocess
import tempfile
from pathlib import Path
from original_bic import BIC, bic_fraction, context, jax, jnp, np, root
from check_pillar_widths import check


def test(side, steps, pol="x", empty_only=False):
    full = steps == (104900 if side == 40 else 209800)
    fn, arrays, _, _ = context(side, pol=pol, interval=None if full else (0, steps))
    fn = jax.jit(fn)
    mode = "--bic-s" if side == 40 else "--bic-m"
    with tempfile.TemporaryDirectory() as directory:
        out = Path(directory)/"state"
        for angle in ([None] if empty_only else [12] if full else [None, 12, 0, -9.5]):
            print("side", side, "steps", steps, "angle", angle, "pol", pol)
            saved = BIC["structure"]["tilt_deg"]
            try:
                BIC["structure"]["tilt_deg"] = angle or 0
                mask = bic_fraction(side) if angle is not None else np.zeros((side,side),np.float32)
            finally:
                BIC["structure"]["tilt_deg"] = saved
            result = jax.block_until_ready(fn(arrays, jnp.asarray(mask)))
            opts = ["--empty"] if angle is None else ["--tilt-deg", str(angle)]
            subprocess.run([root/"build/fdtd_step_kernel", mode, out, pol, "--steps",
                            str(steps), *opts], check=True)
            with out.open("rb") as f:
                assert struct.unpack("3i", f.read(12)) == (side, side, 27*side//4)
                for label, field in zip(("E","H","psi_E","psi_H"), result[:4], strict=True):
                    ref = np.asarray(field)
                    check(label, ref, np.fromfile(f, np.float32, ref.size).reshape(ref.shape))
                assert not f.read(1)
            check("phasor", np.asarray(result[-1]), np.fromfile(str(out)+".phasor",np.complex64).reshape(351,2))


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["empty"]:
        for pol in ("x", "y"):
            test(40,104900,pol,True)
            test(80,4097,pol,True)
        sys.exit(0)
    if sys.argv[1:] == ["full-s"]:
        test(40,104900)
        sys.exit(0)
    test(40,1025)
    test(80,2049)
