"""Check full M prefixes using fdtdx's public stopping-condition interface."""
import os
import subprocess
import sys
from tempfile import TemporaryDirectory

from original_m import build, holo, jax, np, root
from fdtdx.fdtd.stop_conditions import TimeStepCondition


def prefix(arrays, mask, limit):
    class Limit(TimeStepCondition):
        def __call__(self, state, config, objects):
            return state[0] < limit
    return simulate(arrays, mask, Limit())


simulate, arrays, mask, config = build(5, 1, "x")
run = jax.jit(prefix)
base = holo / "profiling"
failed = False
with TemporaryDirectory() as tmp:
    for steps in map(int, sys.argv[1:] or [1, 2, 3, 4, 8, 16, 128]):
        if not 1 <= steps <= 1024:
            raise ValueError("prefix requires 1..1024 steps")
        expected = jax.block_until_ready(run(arrays, mask, steps))
        out = f"{tmp}/state"
        subprocess.run([os.getenv("FDTD_PREFIX_BIN", root/"build/fdtd_step_kernel"), os.getenv("FDTD_PREFIX_CASE", base/"fdtd_M_full_case.bin"),
                        out, str(steps), os.getenv("FDTD_PREFIX_SOURCE", base/"fdtd_M_orig1024_source.bin")], check=True)
        actual = np.memmap(out, np.float32, mode="r", offset=12)
        offset = 0
        for name, field in zip(("E", "H", "psi_E", "psi_H"), expected[:4], strict=True):
            a = np.asarray(field)
            b = actual[offset:offset+a.size].reshape(a.shape)
            offset += a.size
            delta = np.abs(a - b)
            neq = a != b
            first = np.unravel_index(neq.argmax(), a.shape)
            print(steps, name, "array_equal", not neq.any(), "max_abs", delta.max(),
                  "max_rel", (delta/(np.abs(a)+1e-30)).max(), "nonzero", neq.sum(),
                  "first", (tuple(map(int,first)), a[first], b[first]) if neq.any() else "-")
            failed |= bool(neq.any())
        del b, actual
sys.exit(int(failed))
