"""Isolate the Yee interpolation using exactly representable one-step fields."""
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from fdtdx.core.physics.curl import interpolate_fields

bin_dir = Path(__file__).resolve().parents[1] / "build"
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    case, src, det, out = (root / name for name in ("case", "source", "det", "out"))
    for shape in [(4, 2, 5), (1, 4, 3), (2, 1, 1)]:
        nx, ny, nz = shape
        head = struct.pack("3i", *shape)
        # H=0 and lossless media leave E unchanged on the first step.
        fields = np.zeros((48, *shape), np.float32)
        fields[24:42] = 1
        fields[:3] = np.arange(3*nx*ny*nz).reshape(3, *shape)
        case.write_bytes(head + fields.tobytes())
        src.write_bytes(head + struct.pack("2i", 1, 0) + bytes(6*nx*ny*4))
        pad = np.pad(fields[:3], ((0,0),(1,1),(1,1),(0,0)), mode="wrap")
        pad = np.pad(pad, ((0,0),(0,0),(0,0),(1,1)))
        e, _ = interpolate_fields(E_pad=pad, H_pad=np.zeros_like(pad))
        for k in sorted({0, nz//2, nz-1}):
            det.write_bytes(head + struct.pack("2i2f", 1, k, 1, 0))
            expected = np.asarray(e[:2,:,:,k]).mean(axis=(1,2)).astype(np.complex64)
            for opts in ([], ["--fast-detector"], ["--record-detector"], ["--plane-detector"]):
                subprocess.run([bin_dir/"fdtd_step_kernel", case, out, "1", src, det, *opts],
                               check=True)
                actual = np.fromfile(str(out)+".phasor", np.complex64)
                np.testing.assert_array_equal(actual, expected)
            print(shape, k, "array_equal=True max_abs=0 max_rel=0 nonzero=0")
