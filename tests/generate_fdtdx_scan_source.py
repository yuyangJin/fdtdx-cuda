"""Export a source waveform through the original fdtdx JAX scan arithmetic.

This is a reference-side diagnostic.  The CUDA runtime consumes the resulting
binary source table and does not import Python or JAX at runtime.
"""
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
from fdtdx.constants import c as c0, eps0

HOLO = Path(os.environ.get("HOLO_ROOT", "/home/jinyuyang/PACMAN_PROJECT/thuscc/HOLO"))
sys.path.insert(0, str(HOLO / "solver_baseline"))
from bench_fdtdx_optimized import build  # noqa: E402


def main() -> None:
    steps = int(os.environ.get("HOLO_STEPS", "128"))
    dx_nm = float(os.environ.get("HOLO_DX_NM", "5"))
    cells = int(os.environ.get("HOLO_CELLS", "1"))
    output = Path(os.environ.get("HOLO_SOURCE_OUTPUT", "tests/data/scan_source.bin"))
    coeff_output = os.environ.get("HOLO_COEFF_OUTPUT")
    _, arrays0, _, grid, _, objects, config, _ = build(dx_nm, cells, "x", return_context=True)
    source = next(o for o in objects if type(o).__name__ == "UniformPlaneSource")
    nx, ny, nz = grid["nx"], grid["ny"], grid["nz"]
    src_z = source.grid_slice[2].start
    inv_eps = arrays0.inv_permittivities[:, *source.grid_slice]
    inv_mu = arrays0.inv_permeabilities
    h_axis, v_axis = source.horizontal_axis, source.vertical_axis
    sign = 1 if source.direction == "+" else -1
    c = config.courant_number
    dt = config.time_step_duration

    def sample(time_step):
        adj = source.adjust_time_step_by_on_off(time_step)

        def amplitude(offsets, t):
            time = (t + offsets) * dt
            return source.temporal_profile.get_amplitude(
                time=time,
                period=source.wave_character.get_period(),
                phase_shift=source.wave_character.phase_shift,
            ) * source.static_amplitude_factor

        amp_h = amplitude(source._time_offset_H[v_axis], adj)
        amp_hh = amplitude(source._time_offset_H[h_axis], adj)
        amp_eh = amplitude(source._time_offset_E[h_axis], adj + 0.5)
        amp_ev = amplitude(source._time_offset_E[v_axis], adj + 0.5)
        h_v = source._H[v_axis] * amp_h
        h_h = source._H[h_axis] * amp_hh
        e_h = source._E[h_axis] * amp_eh
        e_v = source._E[v_axis] * amp_ev
        h_v = h_v * c * inv_eps[h_axis]
        h_h = h_h * c * inv_eps[v_axis]
        if isinstance(inv_mu, jax.Array) and inv_mu.ndim > 1:
            e_h = e_h * c * inv_mu[v_axis, *source.grid_slice]
            e_v = e_v * c * inv_mu[h_axis, *source.grid_slice]
        else:
            e_h = e_h * c * inv_mu
            e_v = e_v * c * inv_mu
        ee = jnp.zeros((3, nx, ny), dtype=config.dtype)
        hh = jnp.zeros_like(ee)
        # UniformPlaneSource has direction '-'.  Keep the generic sign here
        # to make the diagnostic agree with fdtdx's source update method.
        ee = ee.at[h_axis].add(sign * h_v[..., 0])
        ee = ee.at[v_axis].add(-sign * h_h[..., 0])
        hh = hh.at[v_axis].add(sign * e_h[..., 0])
        hh = hh.at[h_axis].add(-sign * e_v[..., 0])
        return ee, hh

    def body(_, t):
        return None, sample(t)

    _, (src_e, src_h) = jax.lax.scan(body, None, jnp.arange(steps, dtype=jnp.int32))
    src_e = np.asarray(jax.block_until_ready(src_e), dtype=np.float32)
    src_h = np.asarray(jax.block_until_ready(src_h), dtype=np.float32)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as f:
        f.write(struct.pack("3i", nx, ny, nz))
        f.write(struct.pack("2i", steps, src_z))
        src_e.tofile(f)
        src_h.tofile(f)
    if coeff_output:
        alpha = jnp.asarray(arrays0.alpha)
        kappa = jnp.asarray(arrays0.kappa)
        sigma = jnp.asarray(arrays0.sigma)

        def coefficients(a, kap, sig):
            b = jnp.expm1(
                -config.courant_number * config.resolution / c0 / eps0 * (sig / kap + a)
            ) + 1.0
            aa = jnp.nan_to_num(
                (b - 1.0) * sig / (sig + a * kap) / kap,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            return aa, b, 1.0 / kap

        coeff = jax.jit(coefficients)(alpha, kappa, sigma)
        coeff = tuple(np.asarray(jax.block_until_ready(x), dtype=np.float32) for x in coeff)
        np.savez(coeff_output, a=coeff[0], b=coeff[1], invk=coeff[2])
    print(f"scan_source platform={platform} shape={nx}x{ny}x{nz} steps={steps} src_z={src_z}")
    print(f"output={output}")
    if coeff_output:
        print(f"coefficients={coeff_output}")


if __name__ == "__main__":
    main()
