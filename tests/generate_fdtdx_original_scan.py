"""Generate a reference state with unmodified fdtdx curl functions in scan."""
from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

import numpy as np

platform = os.environ.get("FDTD_REFERENCE_PLATFORM", "cuda")
if platform not in {"cpu", "cuda"}:
    raise ValueError("FDTD_REFERENCE_PLATFORM must be cpu or cuda")
os.environ["JAX_PLATFORMS"] = platform
os.environ["JAX_ENABLE_X64"] = "false"

import jax
import jax.numpy as jnp
from fdtdx.core.physics.curl import curl_E as original_curl_E
from fdtdx.core.physics.curl import curl_H as original_curl_H
import fdtdx.fdtd.update as fdtd_update

HOLO = Path(os.environ.get("HOLO_ROOT", "/home/jinyuyang/PACMAN_PROJECT/thuscc/HOLO"))
sys.path.insert(0, str(HOLO / "solver_baseline"))
from bench_fdtdx_optimized import build  # noqa: E402
from common import S, pillar_fraction  # noqa: E402

# bench_fdtdx_optimized installs curl_fast at import time. Restore the actual
# fdtdx implementation before any forward scan is traced.
fdtd_update.curl_E = original_curl_E
fdtd_update.curl_H = original_curl_H
from fdtdx.fdtd.forward import forward  # noqa: E402


def main() -> None:
    steps = int(os.environ.get("HOLO_STEPS", "128"))
    dx_nm = float(os.environ.get("HOLO_DX_NM", "5"))
    cells = int(os.environ.get("HOLO_CELLS", "1"))
    output = Path(os.environ.get("HOLO_EXPECTED_OUTPUT", "tests/data/original_scan_expected.bin"))
    _, arrays0, n1, grid, _, objects, config, key = build(
        dx_nm, cells, "x", return_context=True
    )
    nx, ny, nz = grid["nx"], grid["ny"], grid["nz"]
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
        return forward(
            state=cur,
            config=config,
            objects=objects,
            key=key,
            record_detectors=True,
            record_boundaries=False,
            simulate_boundaries=True,
        ), None

    state, _ = jax.lax.scan(body, state0, None, length=steps)
    state = (jax.block_until_ready(state[0]), jax.tree_util.tree_map(jax.block_until_ready, state[1]))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as f:
        f.write(struct.pack("3i", nx, ny, nz))
        for value in (
            state[1].fields.E,
            state[1].fields.H,
            state[1].fields.psi_E,
            state[1].fields.psi_H,
        ):
            np.asarray(value, dtype=np.float32).tofile(f)
    print(f"reference=unmodified-fdtdx-original-curl-scan platform={platform} "
          f"shape={nx}x{ny}x{nz} steps={steps}")
    print(f"output={output}")


if __name__ == "__main__":
    main()
