"""Evaluate upstream plane source on an otherwise empty field."""
import os
import struct
from original_m import build, holo, jax, jnp, np

src, arr = build(5, 1, "x", source_context=True)
z = src.grid_slice[2].start
for profile in (src._E, src._H, src._time_offset_E, src._time_offset_H):
    plane = np.asarray(profile).reshape(3, -1)
    assert np.all(plane == plane[:, :1]), "M source is not spatially uniform"


def sample(t):
    adj = src.adjust_time_step_by_on_off(t)
    kwargs = dict(inv_permittivities=arr.inv_permittivities,
                  inv_permeabilities=arr.inv_permeabilities, inverse=False)
    e = src.update_E(E=arr.fields.E, time_step=adj, **kwargs)
    h = src.update_H(H=arr.fields.H, time_step=adj + 0.5, **kwargs)
    return e[:, 0, 0, z], h[:, 0, 0, z]


steps = int(os.getenv("FDTD_SOURCE_STEPS", "1024"))
assert steps in (1024, 16784)
source_file = "fdtd_M_full_source.bin" if steps == 16784 else "fdtd_M_orig1024_source.bin"
table = np.memmap(holo/"profiling"/source_file, np.float32,
                  "r", offset=20, shape=(2, steps, 3, 80, 80))
run = jax.jit(sample)
values = np.stack([np.asarray(run(jnp.int32(t))) for t in range(steps)], axis=1)
for i, name in enumerate(("E", "H")):
    a = values[i]
    b = table[i, :, :, 0, 0]
    assert np.all(table[i] == b[..., None, None])
    d = np.abs(a-b)
    print(name, "array_equal", np.array_equal(a,b), "max_abs", d.max(),
          "max_rel", (d/(np.abs(a)+1e-30)).max(), "nonzero", np.count_nonzero(d))
with open(f"tests/data/direct_source_{steps}.bin", "wb") as stream:
    stream.write(struct.pack("5i", 80,80,600,steps,z))
    np.broadcast_to(values[..., None,None], table.shape).copy().tofile(stream)
