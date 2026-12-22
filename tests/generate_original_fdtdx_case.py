"""Generate a small precision case from unmodified fdtdx.

This file intentionally imports fdtdx's original curl implementation. It must
not import any optimized curl or CUDA implementation from this repository.
The output format matches the first-stage CUDA state kernel.  ``--input`` can
reuse a case produced by the pure C++ generator while keeping the reference
update in unmodified fdtdx.
"""
from __future__ import annotations

import argparse
import os
import struct
from pathlib import Path

# Reference generation must be deterministic CPU execution.  ``setdefault``
# allowed a cluster-wide JAX_PLATFORMS=cuda setting to trigger CUDA plugin
# discovery before the explicit CPU configuration took effect.
# CPU is the default because reference generation also runs on login nodes.
# A GPU allocation can explicitly request the original fdtdx JAX CUDA backend
# with FDTD_REFERENCE_PLATFORM=cuda for cross-backend diagnostics.
reference_platform = os.environ.get("FDTD_REFERENCE_PLATFORM", "cpu")
if reference_platform not in {"cpu", "cuda"}:
    raise ValueError("FDTD_REFERENCE_PLATFORM must be cpu or cuda")
os.environ["JAX_PLATFORMS"] = reference_platform
os.environ["JAX_ENABLE_X64"] = "false"

import jax.numpy as jnp
import numpy as np
from fdtdx.config import SimulationConfig
from fdtdx.constants import c as c0, eps0, eta0
from fdtdx.core.physics.curl import curl_E, curl_H


def wrap_pad(x: np.ndarray) -> np.ndarray:
    y = np.pad(x, ((0, 0), (1, 1), (1, 1), (1, 1)), mode="constant")
    y[:, 0, 1:-1, 1:-1] = x[:, -1]
    y[:, -1, 1:-1, 1:-1] = x[:, 0]
    y[:, 1:-1, 0, 1:-1] = x[:, :, -1]
    y[:, 1:-1, -1, 1:-1] = x[:, :, 0]
    return y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, default=17)
    ap.add_argument("--ny", type=int, default=13)
    ap.add_argument("--nz", type=int, default=23)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--lossless", action="store_true")
    ap.add_argument("--pattern", choices=("random", "zero", "constant", "impulse", "extreme", "checkerboard", "sparse", "ramp", "sinusoid", "subnormal"), default="random")
    ap.add_argument("--output", type=Path, default=Path("tests/data/original_case.bin"))
    ap.add_argument("--expected", type=Path, default=Path("tests/data/original_expected.bin"))
    ap.add_argument("--input", type=Path, help="read the initial state and coefficients from a C++-generated case")
    ap.add_argument("--profile", type=Path,
                    help="read original fdtdx alpha/kappa/sigma arrays from an NPZ profile")
    ap.add_argument("--source", type=Path, help="read plane source samples from a C++-generated source file")
    args = ap.parse_args()
    binary_input = None
    if args.input is not None:
        binary_input = args.input.read_bytes()
        if len(binary_input) < 12:
            raise ValueError(f"input case is shorter than its header: {args.input}")
        nx, ny, nz = struct.unpack_from("3i", binary_input, 0)
    else:
        nx, ny, nz = args.nx, args.ny, args.nz
    rng = np.random.default_rng(args.seed)
    shape = (nx, ny, nz)
    config = SimulationConfig(resolution=5e-9, time=1e-15, dtype=jnp.float32, courant_factor=0.99)
    c = np.float32(config.courant_number)

    def rand(n: int, lo: float, hi: float) -> np.ndarray:
        return rng.uniform(lo, hi, size=(n, *shape)).astype(np.float32)

    E = rand(3, -1.0, 1.0)
    H = rand(3, -1.0, 1.0)
    psi_E = rand(6, -0.05, 0.05)
    psi_H = rand(6, -0.05, 0.05)
    if args.pattern == "zero":
        E.fill(0); H.fill(0); psi_E.fill(0); psi_H.fill(0)
    elif args.pattern == "constant":
        # Constant fields have zero interior curl.  They isolate damping,
        # CPML recurrence, and boundary handling from spatial gradients.
        E.fill(np.float32(0.25)); H.fill(np.float32(-0.375))
        psi_E.fill(np.float32(0.0125)); psi_H.fill(np.float32(-0.0175))
    elif args.pattern == "impulse":
        E.fill(0); H.fill(0); psi_E.fill(0); psi_H.fill(0)
        i, j, k = nx // 2, ny // 2, nz // 2
        E[0, i, j, k] = np.float32(1.0)
        H[1, (i + 1) % nx, (j + 2) % ny, (k + 1) % nz] = np.float32(-0.75)
    elif args.pattern == "extreme":
        E = rand(3, -1e-6, 1e-6)
        H = rand(3, -1e4, 1e4)
        psi_E = rand(6, -1e-7, 1e-7)
        psi_H = rand(6, -1e3, 1e3)
    elif args.pattern == "checkerboard":
        # Alternating signs exercise all six nearest-neighbour differences and
        # make periodic wrap-around contributions observable.
        ii, jj, kk = np.indices(shape)
        sign = ((ii + jj + kk) & 1) * 2 - 1
        E = np.stack([(0.25 * sign), (-0.5 * sign), (0.75 * sign)]).astype(np.float32)
        H = np.stack([(-0.35 * sign), (0.6 * sign), (-0.9 * sign)]).astype(np.float32)
        psi_E = np.stack([(0.01 * sign)] * 6).astype(np.float32)
        psi_H = np.stack([(-0.02 * sign)] * 6).astype(np.float32)
    elif args.pattern == "sparse":
        # Several non-coincident points exercise independent propagation paths.
        E.fill(0); H.fill(0); psi_E.fill(0); psi_H.fill(0)
        points = [(0, 0, 0), (nx // 2, ny // 2, nz // 2),
                  (max(nx - 1, 0), max(ny - 1, 0), max(nz - 1, 0))]
        for p, value in zip(points, (0.125, -0.375, 0.875)):
            E[0, p[0], p[1], p[2]] = np.float32(value)
            H[2, p[0], p[1], p[2]] = np.float32(-value)
    elif args.pattern == "ramp":
        # A linear field makes each directional finite difference observable.
        ii, jj, kk = np.indices(shape, dtype=np.float32)
        q = (ii / max(nx, 1) + 2 * jj / max(ny, 1) - 3 * kk / max(nz, 1)).astype(np.float32)
        E = np.stack([0.11 + q, -0.23 + 0.5 * q, 0.37 - 0.25 * q]).astype(np.float32)
        H = np.stack([-0.19 + 0.75 * q, 0.41 - 0.6 * q, -0.07 + 0.33 * q]).astype(np.float32)
        psi_E = np.stack([0.01 * q] * 6).astype(np.float32)
        psi_H = np.stack([-0.015 * q] * 6).astype(np.float32)
    elif args.pattern == "sinusoid":
        # Smooth periodic content exercises cancellation and wrap-around.
        ii, jj, kk = np.indices(shape, dtype=np.float32)
        phase = (2 * np.pi * ii / max(nx, 1) + 4 * np.pi * jj / max(ny, 1)
                 + 6 * np.pi * kk / max(nz, 1)).astype(np.float32)
        s, co = np.sin(phase).astype(np.float32), np.cos(phase).astype(np.float32)
        E = np.stack([0.5 * s, -0.3 * co, 0.2 * (s + co)]).astype(np.float32)
        H = np.stack([-0.4 * co, 0.25 * s, 0.15 * (s - co)]).astype(np.float32)
        psi_E = np.stack([0.005 * s] * 6).astype(np.float32)
        psi_H = np.stack([-0.007 * co] * 6).astype(np.float32)
    elif args.pattern == "subnormal":
        # Exercise IEEE-754 minimum positive values and their cancellation.
        # This case is intentionally separate from ``zero`` because a backend
        # that flushes subnormals to zero can otherwise pass ordinary tests.
        E.fill(0); H.fill(0); psi_E.fill(0); psi_H.fill(0)
        tiny = np.float32(np.nextafter(0.0, 1.0))
        tiny2 = np.float32(tiny * np.float32(2.0))
        E[0, 1 % nx, 1 % ny, 1 % nz] = tiny
        E[0, 2 % nx, 1 % ny, 1 % nz] = tiny2
        H[1, 1 % nx, 2 % ny, 1 % nz] = -tiny
        psi_E[2, 2 % nx, 2 % ny, 2 % nz] = tiny
        psi_H[5, 2 % nx, 2 % ny, 2 % nz] = -tiny2
    alpha = rand(6, 0.01, 0.03)
    kappa = rand(6, 1.0, 1.3)
    sigma = rand(6, 0.001, 0.011)
    invk = (1.0 / kappa).astype(np.float32)
    b = np.asarray(jnp.expm1(-config.courant_number * config.resolution / c0 / eps0 * (jnp.asarray(sigma) / kappa + alpha)) + 1, dtype=np.float32)
    a = np.asarray(jnp.nan_to_num((b - 1) * sigma / (sigma + alpha * kappa) / kappa, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32)
    inv_eps = rand(3, 0.7, 1.2)
    inv_mu = np.ones_like(inv_eps) if args.lossless else rand(3, 0.8, 1.1)
    sigma_E = np.zeros_like(inv_eps) if args.lossless else rand(3, 0.0, 0.02)
    sigma_H = np.zeros_like(inv_eps) if args.lossless else rand(3, 0.0, 0.02)

    if binary_input is not None:
        # The C++ utility and CUDA runtime use component-major arrays in this
        # fixed order.  The reference still performs all updates below with
        # unmodified fdtdx curl_E/curl_H.
        n = nx * ny * nz
        offset = 12
        loaded = []
        for count in (3 * n, 3 * n, 6 * n, 6 * n, 6 * n, 6 * n, 6 * n,
                      3 * n, 3 * n, 3 * n, 3 * n):
            size = count * 4
            if offset + size > len(binary_input):
                raise ValueError(f"input case is truncated: {args.input}")
            loaded.append(np.frombuffer(binary_input, dtype=np.float32,
                                        count=count, offset=offset).copy())
            offset += size
        if offset != len(binary_input):
            raise ValueError(f"input case has trailing bytes: {args.input}")
        shapes = ((3, nx, ny, nz), (3, nx, ny, nz), (6, nx, ny, nz),
                  (6, nx, ny, nz), (6, nx, ny, nz), (6, nx, ny, nz),
                  (6, nx, ny, nz), (3, nx, ny, nz), (3, nx, ny, nz),
                  (3, nx, ny, nz), (3, nx, ny, nz))
        loaded = [value.reshape(shape) for value, shape in zip(loaded, shapes)]
        E, H, psi_E, psi_H, a, b, invk, inv_eps, inv_mu, sigma_E, sigma_H = loaded
        if args.profile is not None:
            profile = np.load(args.profile)
            required = {"alpha", "kappa", "sigma"}
            if set(profile.files) != required:
                raise ValueError(
                    f"profile must contain exactly alpha, kappa, sigma, got {profile.files}")
            alpha = np.asarray(profile["alpha"], dtype=np.float32)
            kappa = np.asarray(profile["kappa"], dtype=np.float32)
            sigma = np.asarray(profile["sigma"], dtype=np.float32)
            expected_shapes = ((6, nx, ny, nz),) * 3
            if (alpha.shape, kappa.shape, sigma.shape) != expected_shapes:
                raise ValueError(
                    f"profile shapes {(alpha.shape, kappa.shape, sigma.shape)} "
                    f"do not match {expected_shapes}")
        else:
            # The runtime format stores the CPML recurrence arrays rather than
            # alpha/kappa/sigma. Reconstruct an equivalent profile before
            # calling the unmodified fdtdx curl implementation. For
            # L=-log(b)/(dt/eps0), r=a/(b-1), kappa=1/invk,
            # sigma=r*L*kappa**2 and alpha=L-sigma/kappa.
            dt_over_eps0 = np.float32(config.time_step_duration / eps0)
            kappa = (1.0 / invk).astype(np.float32)
            delta = (b - np.float32(1.0)).astype(np.float32)
            active = delta != 0.0
            decay = np.zeros_like(b, dtype=np.float32)
            decay[active] = (-np.log1p(delta[active]) / dt_over_eps0).astype(np.float32)
            ratio = np.zeros_like(a, dtype=np.float32)
            ratio[active] = (a[active] / delta[active]).astype(np.float32)
            sigma = (ratio * decay * kappa * kappa).astype(np.float32)
            alpha = (decay - sigma / kappa).astype(np.float32)

    source_e = source_h = None
    source_z = -1
    if args.source is not None:
        source_binary = args.source.read_bytes()
        if len(source_binary) < 20:
            raise ValueError(f"source file is shorter than its header: {args.source}")
        sx, sy, sz = struct.unpack_from("3i", source_binary, 0)
        if (sx, sy, sz) != (nx, ny, nz):
            raise ValueError(f"source shape {(sx, sy, sz)} does not match {(nx, ny, nz)}")
        source_steps, source_z = struct.unpack_from("2i", source_binary, 12)
        if source_steps < args.steps or source_z < 0 or source_z >= nz:
            raise ValueError(f"invalid source metadata in {args.source}")
        plane = nx * ny
        source_count = source_steps * 3 * plane
        offset = 20
        source_bytes = source_count * 4
        if offset + 2 * source_bytes != len(source_binary):
            raise ValueError(f"source file has invalid payload size: {args.source}")
        source_e = np.frombuffer(source_binary, dtype=np.float32,
                                 count=source_count, offset=offset).copy().reshape(source_steps, 3, nx, ny)
        source_h = np.frombuffer(source_binary, dtype=np.float32,
                                 count=source_count, offset=offset + source_bytes).copy().reshape(source_steps, 3, nx, ny)

    def step(fields, step_index):
        e, h, pe, ph = fields
        hp = jnp.asarray(wrap_pad(h))
        curl_h, pe1 = curl_H(config, hp, jnp.asarray(pe), jnp.asarray(alpha), jnp.asarray(kappa), jnp.asarray(sigma), True)
        factor_e = 1 - c * jnp.asarray(sigma_E) * np.float32(eta0) * jnp.asarray(inv_eps) / 2
        e1 = factor_e * jnp.asarray(e) + c * curl_h * jnp.asarray(inv_eps)
        e1 = e1 / (1 + c * jnp.asarray(sigma_E) * np.float32(eta0) * jnp.asarray(inv_eps) / 2)
        if source_e is not None:
            source_plane = jnp.zeros_like(e1).at[:, :, :, source_z].set(jnp.asarray(source_e[step_index]))
            e1 = e1 + source_plane
        ep = jnp.asarray(wrap_pad(np.asarray(e1)))
        curl_e, ph1 = curl_E(config, ep, jnp.asarray(ph), jnp.asarray(alpha), jnp.asarray(kappa), jnp.asarray(sigma), True)
        factor_h = 1 - c * jnp.asarray(sigma_H) / np.float32(eta0) * jnp.asarray(inv_mu) / 2
        h1 = factor_h * jnp.asarray(h) - c * curl_e * jnp.asarray(inv_mu)
        h1 = h1 / (1 + c * jnp.asarray(sigma_H) / np.float32(eta0) * jnp.asarray(inv_mu) / 2)
        if source_h is not None:
            source_plane = jnp.zeros_like(h1).at[:, :, :, source_z].set(jnp.asarray(source_h[step_index]))
            h1 = h1 + source_plane
        return tuple(np.asarray(v, dtype=np.float32) for v in (e1, h1, pe1, ph1))

    fields = (E, H, psi_E, psi_H)
    for step_index in range(args.steps):
        # Preserve the original fdtdx curl operations inside step().
        fields = step(fields, step_index)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.expected.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as f:
        f.write(struct.pack("3i", nx, ny, nz))
        for value in (E, H, psi_E, psi_H, a, b, invk, inv_eps, inv_mu, sigma_E, sigma_H):
            np.asarray(value, dtype=np.float32).tofile(f)
    with args.expected.open("wb") as f:
        f.write(struct.pack("3i", nx, ny, nz))
        for value in fields:
            np.asarray(value, dtype=np.float32).tofile(f)
    print(f"reference=unmodified-fdtdx platform={reference_platform} shape={nx}x{ny}x{nz} steps={args.steps} lossless={args.lossless}")
    print(f"case={args.output} expected={args.expected}")


if __name__ == "__main__":
    main()
