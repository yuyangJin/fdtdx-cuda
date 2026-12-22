"""Test S, M or L detector arithmetic independently of field propagation."""
import os
import struct
import subprocess
import tempfile
from pathlib import Path

from original_m import build, jax, jnp, np, root
from fdtdx.core.physics.curl import interpolate_fields

dx = {"s": 10, "m": 5, "l": 2.5}[os.getenv("FDTD_SIZE", "m")]
det, config = build(dx, 1, "x", detector_context=True)
n = int(400 // dx)
shape = (n, n, 2)
head = struct.pack("3i", *shape)


@jax.jit
def measure(e, steps):
    padded = jnp.pad(e, ((0,0),(1,1),(1,1),(0,0)), mode="wrap")
    padded = jnp.pad(padded, ((0,0),(0,0),(0,0),(1,1)))
    fields, _ = interpolate_fields(padded, jnp.zeros_like(padded))
    # Repeat the interpolated first plane at the detector's physical location.
    plane = jnp.broadcast_to(fields[..., :1], (3,n,n,int(3000//dx)))

    def accumulate(t, state):
        return det.update(t, plane, plane, state, plane, 1.0)

    initial = {"phasor": jnp.zeros((1,1,2), jnp.complex64)}
    return jax.lax.fori_loop(0, steps, accumulate, initial)["phasor"][0,0]


with tempfile.TemporaryDirectory() as tmp:
    case, source, detector, out = (Path(tmp)/s for s in ("case","source","det","out"))
    for seed, steps in [(17,1), (23,19), (89,257)]:
        # Zero inverse permittivity freezes E for a detector-only fixture.
        fields = np.zeros((48,*shape), np.float32)
        fields[24:36] = 1
        fields[39:42] = 1
        fields[:3] = np.random.default_rng(seed).normal(size=fields[:3].shape)
        ref = np.asarray(measure(fields[:3], steps))
        case.write_bytes(head + fields.tobytes())
        header = head + struct.pack("2i", steps, 0)
        source.write_bytes(header + bytes(6*n*n*steps*4))
        detector.write_bytes(header + bytes(8*steps))
        subprocess.run([root/"build/fdtd_step_kernel", case, out, str(steps), source,
                        detector, "--plane-detector", "--detector-clock",
                        str(config.time_step_duration), str(float(det._angular_frequencies[0]))],
                       check=True)
        actual = np.fromfile(str(out)+".phasor", np.complex64)
        d = np.abs(ref-actual)
        print(seed, steps, "array_equal", np.array_equal(ref, actual), "max_abs", d.max(),
              "max_rel", (d/(np.abs(ref)+1e-30)).max(), "nonzero", np.count_nonzero(d))
        assert ref.tobytes() == actual.tobytes()
