"""Diagnostic reference that uses the serialized float32 CPML coefficients.

This is not the production reference.  It keeps the update equations in the
same order as the CUDA kernel while avoiding the binary a/b/invk ->
alpha/kappa/sigma reconstruction used by the fdtdx adapter.  It isolates
coefficient reconstruction rounding from arithmetic-order differences.
"""
from __future__ import annotations

import argparse
import os
import struct
from pathlib import Path

# The project loader intentionally defaults JAX to CPU because the production
# runtime is pure CUDA.  Diagnostics must override that default explicitly so
# their reference backend is visible in the command and cannot silently change.
reference_platform = os.environ.get("FDTD_REFERENCE_PLATFORM", "cuda")
if reference_platform not in {"cpu", "cuda"}:
    raise ValueError("FDTD_REFERENCE_PLATFORM must be cpu or cuda")
os.environ["JAX_PLATFORMS"] = reference_platform
os.environ["JAX_ENABLE_X64"] = "false"

import jax.numpy as jnp
import numpy as np

from fdtdx.constants import eta0 as eta0_constant


def read_case(path: Path):
    raw = path.read_bytes()
    nx, ny, nz = struct.unpack_from("3i", raw, 0)
    n = nx * ny * nz
    offset = 12
    values = []
    for count in (3 * n, 3 * n, 6 * n, 6 * n, 6 * n, 6 * n, 6 * n,
                  3 * n, 3 * n, 3 * n, 3 * n):
        values.append(np.frombuffer(raw, dtype=np.float32, count=count,
                                    offset=offset).copy())
        offset += count * 4
    shapes = ((3, nx, ny, nz), (3, nx, ny, nz), (6, nx, ny, nz),
              (6, nx, ny, nz), (6, nx, ny, nz), (6, nx, ny, nz),
              (6, nx, ny, nz), (3, nx, ny, nz), (3, nx, ny, nz),
              (3, nx, ny, nz), (3, nx, ny, nz))
    return (nx, ny, nz), tuple(jnp.asarray(v.reshape(s))
                               for v, s in zip(values, shapes))


def read_source(path: Path, shape, steps: int):
    raw = path.read_bytes()
    nx, ny, nz = struct.unpack_from("3i", raw, 0)
    if (nx, ny, nz) != shape:
        raise ValueError("source shape mismatch")
    source_steps, source_z = struct.unpack_from("2i", raw, 12)
    plane = nx * ny
    count = source_steps * 3 * plane
    off = 20
    e = np.frombuffer(raw, dtype=np.float32, count=count, offset=off)
    h = np.frombuffer(raw, dtype=np.float32, count=count,
                      offset=off + count * 4)
    if source_steps < steps:
        raise ValueError("source has too few steps")
    return source_z, jnp.asarray(e.reshape(source_steps, 3, nx, ny)), jnp.asarray(h.reshape(source_steps, 3, nx, ny))


def wrap_pad(x):
    # x has component-major shape (3, nx, ny, nz).
    y = jnp.pad(x, ((0, 0), (1, 1), (1, 1), (1, 1)), mode="constant")
    y = y.at[:, 0, 1:-1, 1:-1].set(x[:, -1])
    y = y.at[:, -1, 1:-1, 1:-1].set(x[:, 0])
    y = y.at[:, 1:-1, 0, 1:-1].set(x[:, :, -1])
    y = y.at[:, 1:-1, -1, 1:-1].set(x[:, :, 0])
    return y


def update(fields, coeff, source_e, source_h, source_z, courant):
    e, h, pe, ph = fields
    a, b, invk, inv_eps, inv_mu, sigma_e, sigma_h = coeff
    hp = wrap_pad(h)
    dy_hz = (hp[2] - jnp.roll(hp[2], 1, axis=1))[1:-1, 1:-1, 1:-1]
    dz_hy = (hp[1] - jnp.roll(hp[1], 1, axis=2))[1:-1, 1:-1, 1:-1]
    dz_hx = (hp[0] - jnp.roll(hp[0], 1, axis=2))[1:-1, 1:-1, 1:-1]
    dx_hz = (hp[2] - jnp.roll(hp[2], 1, axis=0))[1:-1, 1:-1, 1:-1]
    dx_hy = (hp[1] - jnp.roll(hp[1], 1, axis=0))[1:-1, 1:-1, 1:-1]
    dy_hx = (hp[0] - jnp.roll(hp[0], 1, axis=1))[1:-1, 1:-1, 1:-1]
    p0 = b[1] * pe[0] + a[1] * dy_hz
    p1 = b[2] * pe[1] + a[2] * dz_hy
    p2 = b[2] * pe[2] + a[2] * dz_hx
    p3 = b[0] * pe[3] + a[0] * dx_hz
    p4 = b[0] * pe[4] + a[0] * dx_hy
    p5 = b[1] * pe[5] + a[1] * dy_hx
    pe1 = jnp.stack((p0, p1, p2, p3, p4, p5))
    cx = (invk[1] * dy_hz + p0) - (invk[2] * dz_hy + p1)
    cy = (invk[2] * dz_hx + p2) - (invk[0] * dx_hz + p3)
    cz = (invk[0] * dx_hy + p4) - (invk[1] * dy_hx + p5)
    f = 1.0 - courant * sigma_e * np.float32(eta0_constant) * inv_eps / 2.0
    e1 = f * e + courant * jnp.stack((cx, cy, cz)) * inv_eps
    e1 = e1 / (1.0 + courant * sigma_e * np.float32(eta0_constant) * inv_eps / 2.0)
    src = jnp.zeros_like(e1).at[:, :, :, source_z].set(source_e)
    e1 = e1 + src

    ep = wrap_pad(e1)
    dy_ez = (jnp.roll(ep[2], -1, axis=1) - ep[2])[1:-1, 1:-1, 1:-1]
    dz_ey = (jnp.roll(ep[1], -1, axis=2) - ep[1])[1:-1, 1:-1, 1:-1]
    dz_ex = (jnp.roll(ep[0], -1, axis=2) - ep[0])[1:-1, 1:-1, 1:-1]
    dx_ez = (jnp.roll(ep[2], -1, axis=0) - ep[2])[1:-1, 1:-1, 1:-1]
    dx_ey = (jnp.roll(ep[1], -1, axis=0) - ep[1])[1:-1, 1:-1, 1:-1]
    dy_ex = (jnp.roll(ep[0], -1, axis=1) - ep[0])[1:-1, 1:-1, 1:-1]
    q0 = b[4] * ph[0] + a[4] * dy_ez
    q1 = b[5] * ph[1] + a[5] * dz_ey
    q2 = b[5] * ph[2] + a[5] * dz_ex
    q3 = b[3] * ph[3] + a[3] * dx_ez
    q4 = b[3] * ph[4] + a[3] * dx_ey
    q5 = b[4] * ph[5] + a[4] * dy_ex
    ph1 = jnp.stack((q0, q1, q2, q3, q4, q5))
    cx = (invk[1] * dy_ez + q0) - (invk[2] * dz_ey + q1)
    cy = (invk[2] * dz_ex + q2) - (invk[0] * dx_ez + q3)
    cz = (invk[0] * dx_ey + q4) - (invk[1] * dy_ex + q5)
    f = 1.0 - courant * sigma_h / np.float32(eta0_constant) * inv_mu / 2.0
    h1 = f * h - courant * jnp.stack((cx, cy, cz)) * inv_mu
    h1 = h1 / (1.0 + courant * sigma_h / np.float32(eta0_constant) * inv_mu / 2.0)
    src = jnp.zeros_like(h1).at[:, :, :, source_z].set(source_h)
    h1 = h1 + src
    return tuple(jnp.asarray(v, dtype=jnp.float32) for v in (e1, h1, pe1, ph1))


def write_state(path: Path, shape, fields):
    with path.open("wb") as f:
        f.write(struct.pack("3i", *shape))
        for value in fields:
            np.asarray(value, dtype=np.float32).tofile(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    shape, values = read_case(args.input)
    e, h, pe, ph, a, b, invk, inv_eps, inv_mu, sigma_e, sigma_h = values
    source_z, source_e, source_h = read_source(args.source, shape, args.steps)
    courant = np.float32(0.99 / 1.7320508075688772)
    coeff_e = (a, b, invk, inv_eps, inv_mu, sigma_e, sigma_h)
    coeff_h = coeff_e
    fields = (e, h, pe, ph)
    for step in range(args.steps):
        fields = update(fields, coeff_e, source_e[step], source_h[step], source_z,
                        courant)
    write_state(args.output, shape, fields)
    print(
        f"stored_coefficient_diagnostic platform={reference_platform} "
        f"steps={args.steps} output={args.output}"
    )


if __name__ == "__main__":
    main()
