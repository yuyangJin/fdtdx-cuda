"""Compare changing fields across a full detector batch and a partial tail."""
from pathlib import Path
import subprocess
import tempfile

from original_bic import context, jax, jnp, np, root
from fdtdx.core.physics.curl import interpolate_fields


def check(side):
    detector, config = context(side, detector_context=True)
    depth = 32 if side == 40 else 24

    @jax.jit
    def measure(fields, first, count):
        def sample(t, state):
            padded = jnp.pad(fields[t], ((0, 0), (1, 1), (1, 1), (0, 0)), mode="wrap")
            padded = jnp.pad(padded, ((0, 0), (0, 0), (0, 0), (1, 1)))
            values, _ = interpolate_fields(padded, jnp.zeros_like(padded))
            plane = jnp.broadcast_to(values[..., :1], (3, side, side, 27*side//4))
            return detector.update(first+t, plane, plane, state, plane, 1.0)

        initial = {"phasor": jnp.zeros((1, 351, 2), jnp.complex64)}
        return jax.lax.fori_loop(0, count, sample, initial)["phasor"][0]

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"probe"
        for count in (1, depth-1, depth, depth+1, 2*depth, 2*depth+7):
            first = config.time_steps_total-count if count > depth else 937
            rng = np.random.default_rng(78+side+count)
            fields = rng.normal(size=(2*depth+7, 3, side, side, 2)).astype(np.float32)
            fields[:count].tofile(path.with_suffix(".in"))
            ref = np.asarray(measure(fields, first, count))
            subprocess.run([root/"build/bic_detector", str(side), str(first),
                            str(count), path, "batch"], check=True)
            out = np.fromfile(path.with_suffix(".out"), np.complex64).reshape(351, 2)
            delta = np.abs(out-ref)
            print(side, first, count, "array_equal", np.array_equal(ref, out),
                  "max_abs", delta.max(), "max_rel", (delta/(np.abs(ref)+1e-30)).max(),
                  "nonzero", np.count_nonzero(delta), flush=True)
            assert out.tobytes() == ref.tobytes()


for n in (40, 80):
    check(n)
