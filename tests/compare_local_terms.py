"""Compare one-cell CUDA update terms with the original fdtdx scan terms.

The CUDA state file is the state immediately before the diagnostic step.  Its
four field arrays are combined with the original case's material and CPML
arrays.  Calculations intentionally round to float32 after every elementary
operation to mirror the CUDA kernel's ``--fmad=false`` arithmetic order.
"""
from __future__ import annotations

import argparse
import struct

import numpy as np


def read_case(path):
    raw = open(path, "rb").read()
    nx, ny, nz = struct.unpack_from("3i", raw)
    n = nx * ny * nz
    off = 12
    arrays = []
    for count in (3 * n, 3 * n, 6 * n, 6 * n, 6 * n, 6 * n, 6 * n,
                  3 * n, 3 * n, 3 * n, 3 * n):
        arrays.append(np.frombuffer(raw, dtype=np.float32, count=count, offset=off).copy())
        off += count * 4
    if off != len(raw):
        raise ValueError(f"case has unexpected size: {path}")
    return (nx, ny, nz), arrays


def read_state(path, shape):
    raw = open(path, "rb").read()
    dims = struct.unpack_from("3i", raw)
    if dims != shape:
        raise ValueError(f"state shape {dims} does not match {shape}")
    n = shape[0] * shape[1] * shape[2]
    off = 12
    out = []
    for count in (3 * n, 3 * n, 6 * n, 6 * n):
        out.append(np.frombuffer(raw, dtype=np.float32, count=count, offset=off).copy())
        off += count * 4
    if off != len(raw):
        raise ValueError(f"state has unexpected size: {path}")
    return out


def read_terms(path):
    raw = open(path, "rb").read()
    meta = struct.unpack_from("7i", raw)
    count = meta[3] * 18
    values = np.frombuffer(raw, dtype=np.float32, count=count, offset=28).copy()
    if len(raw) != 28 + count * 4:
        raise ValueError(f"terms file has unexpected size: {path}")
    return meta, values.reshape(meta[3], 18)


def f(value):
    return np.float32(value)


def make_term(case_path, state_path, i, j, k):
    (nx, ny, nz), values = read_case(case_path)
    E, H, psi_e, psi_h, a, b, invk, inv_eps, inv_mu, sigma_e, sigma_h = values
    E, H, psi_e, psi_h = read_state(state_path, (nx, ny, nz))
    n = nx * ny * nz
    q = (i * ny + j) * nz + k
    im = nx - 1 if i == 0 else i - 1
    jm = ny - 1 if j == 0 else j - 1
    ip = 0 if i + 1 == nx else i + 1
    jp = 0 if j + 1 == ny else j + 1
    qm_i = (im * ny + j) * nz + k
    qm_j = (i * ny + jm) * nz + k
    qp_i = (ip * ny + j) * nz + k
    qp_j = (i * ny + jp) * nz + k
    qm_k = -1 if k == 0 else q - 1
    qp_k = -1 if k + 1 == nz else q + 1
    c = f(0.99 / 1.7320508075688772)
    eta0 = f(376.730313668)

    def e_update_at(q0):
        ii = q0 // (ny * nz)
        rem = q0 % (ny * nz)
        jj, kk = divmod(rem, nz)
        iim = nx - 1 if ii == 0 else ii - 1
        jjm = ny - 1 if jj == 0 else jj - 1
        qmi = (iim * ny + jj) * nz + kk
        qmj = (ii * ny + jjm) * nz + kk
        qmk = -1 if kk == 0 else q0 - 1
        h0, h1, h2 = H[q0], H[n + q0], H[2 * n + q0]
        prev0 = f(0.0) if qmk < 0 else H[qmk]
        prev1 = f(0.0) if qmk < 0 else H[n + qmk]
        dy_hz = f(h2 - H[2 * n + qmj])
        dz_hy = f(h1 - prev1)
        dz_hx = f(h0 - prev0)
        dx_hz = f(h2 - H[2 * n + qmi])
        dx_hy = f(h1 - H[n + qmi])
        dy_hx = f(h0 - H[qmj])
        p0 = f(f(b[n + q0] * psi_e[q0]) + f(a[n + q0] * dy_hz))
        p1 = f(f(b[2 * n + q0] * psi_e[n + q0]) + f(a[2 * n + q0] * dz_hy))
        p2 = f(f(b[2 * n + q0] * psi_e[2 * n + q0]) + f(a[2 * n + q0] * dz_hx))
        p3 = f(f(b[q0] * psi_e[3 * n + q0]) + f(a[q0] * dx_hz))
        p4 = f(f(b[q0] * psi_e[4 * n + q0]) + f(a[q0] * dx_hy))
        p5 = f(f(b[n + q0] * psi_e[5 * n + q0]) + f(a[n + q0] * dy_hx))
        cx = f(f(f(invk[n + q0] * dy_hz) + p0) - f(f(invk[2 * n + q0] * dz_hy) + p1))
        cy = f(f(f(invk[2 * n + q0] * dz_hx) + p2) - f(f(invk[q0] * dx_hz) + p3))
        cz = f(f(f(invk[q0] * dx_hy) + p4) - f(f(invk[n + q0] * dy_hx) + p5))
        out = []
        for comp, curl in enumerate((cx, cy, cz)):
            se, ie = sigma_e[comp * n + q0], inv_eps[comp * n + q0]
            half = f(c * se * eta0 * ie / f(2.0))
            f0 = f(f(1.0) - half)
            ev = f(f(f0 * E[comp * n + q0]) + f(f(c * curl) * ie))
            if se != 0.0:
                ev = f(ev / f(f(1.0) + half))
            out.append(ev)
        return (cx, cy, cz), out

    curl_h, e_values = e_update_at(q)

    def e_at(q0, comp):
        return e_update_at(q0)[1][comp]

    e_q = e_values
    e_qi = [e_at(qp_i, comp) for comp in range(3)]
    e_qj = [e_at(qp_j, comp) for comp in range(3)]
    e_qk = [f(0.0) if qp_k < 0 else e_at(qp_k, comp) for comp in range(3)]
    dy_ez = f(e_qj[2] - e_q[2])
    dz_ey = f(e_qk[1] - e_q[1])
    dz_ex = f(e_qk[0] - e_q[0])
    dx_ez = f(e_qi[2] - e_q[2])
    dx_ey = f(e_qi[1] - e_q[1])
    dy_ex = f(e_qj[0] - e_q[0])
    derivatives = (dy_ez, dz_ey, dz_ex, dx_ez, dx_ey, dy_ex)
    p0 = f(f(b[4 * n + q] * psi_h[q]) + f(a[4 * n + q] * dy_ez))
    p1 = f(f(b[5 * n + q] * psi_h[n + q]) + f(a[5 * n + q] * dz_ey))
    p2 = f(f(b[5 * n + q] * psi_h[2 * n + q]) + f(a[5 * n + q] * dz_ex))
    p3 = f(f(b[3 * n + q] * psi_h[3 * n + q]) + f(a[3 * n + q] * dx_ez))
    p4 = f(f(b[3 * n + q] * psi_h[4 * n + q]) + f(a[3 * n + q] * dx_ey))
    p5 = f(f(b[4 * n + q] * psi_h[5 * n + q]) + f(a[4 * n + q] * dy_ex))
    cx = f(f(f(invk[n + q] * dy_ez) + p0) - f(f(invk[2 * n + q] * dz_ey) + p1))
    cy = f(f(f(invk[2 * n + q] * dz_ex) + p2) - f(f(invk[q] * dx_ez) + p3))
    cz = f(f(f(invk[q] * dx_ey) + p4) - f(f(invk[n + q] * dy_ex) + p5))
    h_values = []
    for comp, curl in enumerate((cx, cy, cz)):
        sh, imv = sigma_h[comp * n + q], inv_mu[comp * n + q]
        half = f(c * sh / eta0 * imv / f(2.0))
        f0 = f(f(1.0) - half)
        hv = f(f(f0 * H[comp * n + q]) - f(f(c * curl) * imv))
        if sh != 0.0:
            hv = f(hv / f(f(1.0) + half))
        h_values.append(hv)
    return np.asarray((*curl_h, *e_values, *derivatives, cx, cy, cz, *h_values), dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("state_before_step")
    ap.add_argument("reference_terms")
    ap.add_argument("i", type=int)
    ap.add_argument("j", type=int)
    ap.add_argument("k", type=int)
    args = ap.parse_args()
    meta, reference = read_terms(args.reference_terms)
    actual = make_term(args.case, args.state_before_step, args.i, args.j, args.k)
    expected = reference[-1]
    delta = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    print(f"terms_array_equal={np.array_equal(actual, expected)} max_abs={delta.max():.9g} nonzero={np.count_nonzero(actual != expected)}")
    for offset, name, width in ((0, "curl_H", 3), (3, "E_after", 3),
                                (6, "derivatives", 6), (12, "curl_E", 3),
                                (15, "H_after", 3)):
        d = delta[offset:offset + width]
        print(f"{name}_max_abs={d.max():.9g} actual={actual[offset:offset + width]} reference={expected[offset:offset + width]}")
    if not np.array_equal(actual, expected):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
