"""Check that serial and fast detector paths leave the FDTD state unchanged.

The detector reduction order may change the phasor.  This verifier therefore
checks the state payload byte-for-byte and reports the phasor difference
separately.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def read_state(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("rb") as f:
        shape = np.fromfile(f, count=3, dtype=np.int32)
        if shape.size != 3:
            raise ValueError(f"invalid state header in {path}")
        data = np.fromfile(f, dtype=np.float32)
    return shape, data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial", type=Path, required=True)
    ap.add_argument("--fast", type=Path, required=True)
    args = ap.parse_args()

    hs, serial = read_state(args.serial)
    hf, fast = read_state(args.fast)
    if not np.array_equal(hs, hf):
        raise SystemExit(f"shape mismatch {tuple(hs)} vs {tuple(hf)}")
    if not np.array_equal(serial, fast):
        d = serial - fast
        raise SystemExit(
            f"state mismatch max_abs={np.max(np.abs(d))} "
            f"nonzero={np.count_nonzero(d)}"
        )

    serial_phasor = np.fromfile(str(args.serial) + ".phasor", dtype=np.complex64)
    fast_phasor = np.fromfile(str(args.fast) + ".phasor", dtype=np.complex64)
    if serial_phasor.shape != fast_phasor.shape:
        raise SystemExit("phasor shape mismatch")
    print(
        "state_array_equal=True",
        "phasor_max_abs=",
        float(np.max(np.abs(serial_phasor - fast_phasor))),
    )


if __name__ == "__main__":
    main()
