"""Compare all 702 complex outputs, including high step indices."""
import argparse
import subprocess
from original_bic import context, jax, jnp, np, root
from fdtdx.core.physics.curl import interpolate_fields


def generate(side, uniform):
    det, config = context(side, detector_context=True)
    print(side, config.time_steps_total, config.time_step_duration, det.grid_slice)
    np.asarray(det._angular_frequencies).tofile(root/f"build/omega_{side}.bin")

    @jax.jit
    def measure(e, first, steps):
        padded = jnp.pad(e, ((0,0),(1,1),(1,1),(0,0)), mode="wrap")
        padded = jnp.pad(padded, ((0,0),(0,0),(0,0),(1,1)))
        fields, _ = interpolate_fields(padded, jnp.zeros_like(padded))
        plane = jnp.broadcast_to(fields[..., :1], (3,side,side,27*side//4))

        def accumulate(t, state):
            return det.update(t, plane, plane, state, plane, 1.0)

        initial = {"phasor": jnp.zeros((1,351,2), jnp.complex64)}
        return jax.lax.fori_loop(first, first+steps, accumulate, initial)["phasor"][0]

    for first, steps in cases(side):
        prefix = root/f"build/probe_{side}_{first}_{steps}"
        if uniform:
            prefix = prefix.with_suffix(".uniform")
        e = np.random.default_rng(63+first+steps).normal(size=(3,side,side,2)).astype(np.float32)
        if uniform:
            e[:] = e[:, :1, :1, :].copy()
        e.tofile(str(prefix)+".in")
        ref = np.asarray(measure(e, first, steps))
        ref.tofile(str(prefix)+".ref")
        print(first, steps, ref[0], ref[-1])


def cases(side):
    return [(0,1), (1,1), (0,19), (937,257), (104800 if side==40 else 209700,17)]


def compare(side, uniform):
    ok = True
    for first, steps in cases(side):
        prefix = root/f"build/probe_{side}_{first}_{steps}"
        if uniform:
            prefix = prefix.with_suffix(".uniform")
        for layout in (("uniform",) if uniform else ("xyz","zxy","g1","g3","g9")):
            subprocess.run([root/"build/bic_detector", str(side), str(first), str(steps),
                            prefix, layout], check=True)
            for label, expected, actual in (
                ("omega", root/f"build/omega_{side}.bin", str(prefix)+".omega"),
                ("phasor", str(prefix)+".ref", str(prefix)+".out")):
                dtype = np.float32 if label == "omega" else np.complex64
                ref, out = (np.fromfile(p, dtype) for p in (expected,actual))
                assert ref.size == out.size == (351 if label == "omega" else 702)
                d = np.abs(ref-out)
                print(side, first, steps, layout, label, "array_equal", np.array_equal(ref,out),
                      "max_abs", d.max(), "max_rel", (d/(np.abs(ref)+1e-30)).max(),
                      "nonzero", np.count_nonzero(d))
                ok &= ref.tobytes() == out.tobytes()
    return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("generate","compare","both"), default="both", nargs="?")
    parser.add_argument("--uniform", action="store_true")
    args = parser.parse_args()
    good = True
    for side in (40,80):
        if args.mode != "compare":
            generate(side, args.uniform)
        if args.mode != "generate":
            good &= compare(side, args.uniform)
    if not good:
        raise SystemExit(1)
