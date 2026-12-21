"""Export local curl/update terms from the unmodified fdtdx scan path.

The output contains, for one cell and every step, ``curl_H``, the E state after
the E update, ``curl_E``, and the H state after the H update.  It is a compact
diagnostic for finding the first arithmetic divergence without storing full
three-dimensional checkpoints.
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

from generate_fdtdx_original_scan import S, build, original_curl_E, original_curl_H, pillar_fraction
import fdtdx.fdtd.update as fdtd_update
from fdtdx.fdtd.update import update_E, update_H


def wrap_pad(x: jax.Array) -> jax.Array:
    """Match the periodic x/y and zero z padding used by the original case tool."""
    padded = jnp.pad(x, ((0, 0), (1, 1), (1, 1), (1, 1)), mode="constant")
    padded = padded.at[:, 0, 1:-1, 1:-1].set(x[:, -1])
    padded = padded.at[:, -1, 1:-1, 1:-1].set(x[:, 0])
    padded = padded.at[:, 1:-1, 0, 1:-1].set(x[:, :, -1])
    padded = padded.at[:, 1:-1, -1, 1:-1].set(x[:, :, 0])
    return padded


def main() -> None:
    steps = int(os.environ.get("HOLO_STEPS", "128"))
    dx_nm = float(os.environ.get("HOLO_DX_NM", "5"))
    cells = int(os.environ.get("HOLO_CELLS", "1"))
    i = int(os.environ.get("HOLO_TRACE_I", "17"))
    j = int(os.environ.get("HOLO_TRACE_J", "25"))
    k = int(os.environ.get("HOLO_TRACE_K", "355"))
    output = Path(os.environ.get("HOLO_TERMS_OUTPUT", "tests/data/original_scan_terms.bin"))

    # Keep the update module on the original curl implementation even though
    # this script imports the benchmark setup through the diagnostic module.
    fdtd_update.curl_E = original_curl_E
    fdtd_update.curl_H = original_curl_H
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

    def body(cur, _):
        time_step, current = cur
        h_pad = wrap_pad(current.fields.H)
        curl_h, _ = original_curl_H(
            config, h_pad, current.fields.psi_E,
            current.alpha, current.kappa, current.sigma, True
        )
        after_e = update_E(
            time_step=time_step,
            arrays=current,
            objects=objects,
            config=config,
            simulate_boundaries=True,
        )
        e_pad = wrap_pad(after_e.fields.E)
        center = (slice(1, -1), slice(1, -1), slice(1, -1))
        dy_ez = e_pad[2, 1:-1, 2:, 1:-1] - e_pad[2, center[0], center[1], center[2]]
        dz_ey = e_pad[1, 1:-1, 1:-1, 2:] - e_pad[1, center[0], center[1], center[2]]
        dz_ex = e_pad[0, 1:-1, 1:-1, 2:] - e_pad[0, center[0], center[1], center[2]]
        dx_ez = e_pad[2, 2:, 1:-1, 1:-1] - e_pad[2, center[0], center[1], center[2]]
        dx_ey = e_pad[1, 2:, 1:-1, 1:-1] - e_pad[1, center[0], center[1], center[2]]
        dy_ex = e_pad[0, 1:-1, 2:, 1:-1] - e_pad[0, center[0], center[1], center[2]]
        derivatives = jnp.stack(
            (dy_ez[i, j, k], dz_ey[i, j, k], dz_ex[i, j, k],
             dx_ez[i, j, k], dx_ey[i, j, k], dy_ex[i, j, k])
        )
        curl_e, _ = original_curl_E(
            config, e_pad, after_e.fields.psi_H,
            after_e.alpha, after_e.kappa, after_e.sigma, True
        )
        after_h = update_H(
            time_step=time_step,
            arrays=after_e,
            objects=objects,
            config=config,
            simulate_boundaries=True,
        )
        terms = jnp.concatenate(
            (
                curl_h[:, i, j, k],
                after_e.fields.E[:, i, j, k],
                derivatives,
                curl_e[:, i, j, k],
                after_h.fields.H[:, i, j, k],
            )
        )
        return (time_step + 1, after_h), terms

    _, terms = jax.lax.scan(body, state0, None, length=steps)
    terms = np.asarray(jax.block_until_ready(terms), dtype=np.float32)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as f:
        f.write(struct.pack("7i", nx, ny, nz, steps, i, j, k))
        terms.tofile(f)
    print(
        f"reference=unmodified-fdtdx-original-curl-scan-terms platform={platform} "
        f"shape={nx}x{ny}x{nz} steps={steps} cell={(i, j, k)}"
    )
    print(f"output={output}")


if __name__ == "__main__":
    main()
