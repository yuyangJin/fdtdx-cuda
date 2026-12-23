#!/usr/bin/env python3
"""Create an isotropic, z-profile case accepted by the multi-GPU domain path."""
import argparse
import struct

import numpy as np


parser = argparse.ArgumentParser()
parser.add_argument("output")
parser.add_argument("nx", type=int)
parser.add_argument("ny", type=int)
parser.add_argument("nz", type=int)
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--zero", action="store_true")
parser.add_argument("--vacuum", action="store_true")
args = parser.parse_args()

nx, ny, nz = args.nx, args.ny, args.nz
rng = np.random.default_rng(args.seed)
E = np.zeros((3, nx, ny, nz), dtype=np.float32)
H = np.zeros_like(E)
psi_E = np.zeros((6, nx, ny, nz), dtype=np.float32)
psi_H = np.zeros_like(psi_E)
if not args.zero:
    E[:] = rng.uniform(-0.2, 0.2, E.shape).astype(np.float32)
    H[:] = rng.uniform(-0.2, 0.2, H.shape).astype(np.float32)
    psi_E[:] = rng.uniform(-0.01, 0.01, psi_E.shape).astype(np.float32)
    psi_H[:] = rng.uniform(-0.01, 0.01, psi_H.shape).astype(np.float32)

# Only z-directed CPML profiles are active. This is the domain path's general
# supported case and keeps all x/y profile entries at their vacuum values.
a = np.zeros((6, nx, ny, nz), dtype=np.float32)
b = np.ones_like(a)
if not args.vacuum:
    for component in (2, 5):
        a[component, :, :, :3] = np.float32(0.02)
        a[component, :, :, -3:] = np.float32(0.02)
        b[component, :, :, :3] = np.float32(0.9)
        b[component, :, :, -3:] = np.float32(0.9)

invk = np.ones((6, nx, ny, nz), dtype=np.float32)
inv_eps = np.ones((3, nx, ny, nz), dtype=np.float32)
if not args.vacuum:
    inv_eps[:, ::3, ::4, :] = np.float32(0.8)
    inv_eps[:, 1::5, 2::5, :] = np.float32(1.2)
inv_mu = np.ones_like(inv_eps)
sigma_e = np.zeros_like(inv_eps)
sigma_h = np.zeros_like(inv_eps)

with open(args.output, "wb") as stream:
    stream.write(struct.pack("3i", nx, ny, nz))
    for array in (E, H, psi_E, psi_H, a, b, invk, inv_eps,
                  inv_mu, sigma_e, sigma_h):
        array.tofile(stream)
