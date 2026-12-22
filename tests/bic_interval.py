"""Resume an upstream multi-wavelength run with all fields and 702 complex accumulators."""
import argparse
import os
import time

from original_bic import bic_fraction, context, jax, jnp, np, root


def run(side, case, begin, end):
    total = 104900 if side == 40 else 209800
    if not 0 <= begin < end <= total:
        raise ValueError("invalid BIC step interval")
    folder = root/"tests/data"
    folder.mkdir(exist_ok=True)
    base = f"bic_{side}_{case}"
    fields = ("E","H","psi_E","psi_H")
    simulate, arrays, _, config = context(side, interval=(begin,end))
    assert total == config.time_steps_total
    if begin:
        state = arrays.fields
        with np.load(folder/f"{base}_{begin}.npz") as saved:
            for key in fields:
                src = saved[key]
                dst = getattr(state,key)
                assert src.shape == dst.shape and src.dtype == dst.dtype
                state = state.aset(key,jnp.asarray(src))
            ph = saved["phasor"]
            assert ph.shape == (351,2) and ph.dtype == np.complex64
        arrays = arrays.aset("fields",state)
        arrays = arrays.aset("detector_states",{"ph":{"phasor":jnp.asarray(ph)[None]}})
    mask = jnp.asarray(bic_fraction(side) if case == "bars" else np.zeros((side,side),np.float32))
    print(base, begin, end)
    jax.block_until_ready((arrays,mask))
    start = time.perf_counter()
    fn = jax.jit(simulate).lower(arrays,mask).compile()
    print("compile_s", time.perf_counter()-start)
    start = time.perf_counter()
    result = jax.block_until_ready(fn(arrays,mask))
    print("run_s", time.perf_counter()-start)
    output = dict(zip((*fields,"phasor"),map(np.asarray,result),strict=True))
    assert all(np.isfinite(x).all() for x in output.values())
    temporary = folder/f"{base}_{end}.{os.getpid()}.tmp.npz"
    np.savez(temporary,**output)
    temporary.replace(folder/f"{base}_{end}.npz")
    if end == total:
        phasor = output["phasor"]
        dest = folder/f"{base}.bin"
        if dest.exists():
            assert dest.read_bytes() == phasor.tobytes()
            print("single_run_bitwise_equal=true")
        else:
            phasor.tofile(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("side",type=int,choices=(40,80))
    parser.add_argument("case",choices=("bars","empty"))
    parser.add_argument("begin",type=int)
    parser.add_argument("end",type=int)
    args = parser.parse_args()
    run(args.side,args.case,args.begin,args.end)
