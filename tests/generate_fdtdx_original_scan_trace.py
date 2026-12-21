"""Export a per-cell trace from the unmodified fdtdx curl scan path.

This is a reference-side diagnostic.  It deliberately imports the setup used by
``generate_fdtdx_original_scan.py``, which restores fdtdx's original
``curl_E`` and ``curl_H`` after the HOLO benchmark module is imported.  The
CUDA runtime never imports this file.
"""
from __future__ import annotations

import os
import struct
from pathlib import Path

import numpy as np

platform = os.environ.get("FDTD_REFERENCE_PLATFORM", "cuda")
if platform not in {"cpu", "cuda"}:
    raise ValueError("FDTD_REFERENCE_PLATFORM must be cpu or cuda")
os.environ["JAX_PLATFORMS"] = platform
os.environ["JAX_ENABLE_X64"] = "false"

import jax
import jax.numpy as jnp

from generate_fdtdx_original_scan import S, build, forward, pillar_fraction


def main() -> None:
    steps = int(os.environ.get("HOLO_STEPS", "128"))
    dx_nm = float(os.environ.get("HOLO_DX_NM", "5"))
    cells = int(os.environ.get("HOLO_CELLS", "1"))
    i = int(os.environ.get("HOLO_TRACE_I", "17"))
    j = int(os.environ.get("HOLO_TRACE_J", "25"))
    k = int(os.environ.get("HOLO_TRACE_K", "355"))
    output = Path(os.environ.get("HOLO_TRACE_OUTPUT", "tests/data/original_scan_trace.bin"))

    _, arrays0, n1, grid, _, objects, config, key = build(
        dx_nm, cells, "x", return_context=True
    )
    nx, ny, nz = grid["nx"], grid["ny"], grid["nz"]
    if not (0 <= i < nx and 0 <= j < ny and 0 <= k < nz):
        raise ValueError(f"trace cell {(i, j, k)} outside {(nx, ny, nz)}")
    pillar = next(o for o in objects if getattr(o, "name", "") == "pillar_layer")
    z0, z1 = pillar.grid_slice[2].start, pillar.grid_slice[2].stop
    eps_r = S["n_pillar"] ** 2 - S["k_pillar"] ** 2
    mask = jnp.asarray(pillar_fraction(n1, 8, 1), dtype=config.dtype)
    m = mask[None, :, :, None]
    inv_p = jnp.asarray(1.0 / eps_r, config.dtype)
    inv = jnp.broadcast_to(
        1.0 + m * (inv_p - 1.0),
        (arrays0.inv_permittivities.shape[0], nx, ny, z1 - z0),
    )
    arrays = arrays0.reset().at["inv_permittivities"].set(
        arrays0.inv_permittivities.at[:, :, :, z0:z1].set(inv)
    )
    state0 = (jnp.asarray(0, dtype=jnp.int32), arrays)

    def select(state):
        fields = state[1].fields
        return jnp.concatenate(
            (
                fields.E[:, i, j, k],
                fields.H[:, i, j, k],
                fields.psi_E[:, i, j, k],
                fields.psi_H[:, i, j, k],
            )
        )

    def body(cur, _):
        nxt = forward(
            state=cur,
            config=config,
            objects=objects,
            key=key,
            record_detectors=True,
            record_boundaries=False,
            simulate_boundaries=True,
        )
        return nxt, select(nxt)

    _, trace = jax.lax.scan(body, state0, None, length=steps)
    trace = np.asarray(jax.block_until_ready(trace), dtype=np.float32)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as f:
        f.write(struct.pack("7i", nx, ny, nz, steps, i, j, k))
        trace.tofile(f)
    print(
        f"reference=unmodified-fdtdx-original-curl-scan-trace platform={platform} "
        f"shape={nx}x{ny}x{nz} steps={steps} cell={(i, j, k)}"
    )
    print(f"output={output}")


if __name__ == "__main__":
    main()
