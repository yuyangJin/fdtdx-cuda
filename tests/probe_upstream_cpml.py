"""Isolate a and b in psi_next = b*psi + a*dz using upstream curls."""
import shutil
from original_m import build, holo, jax, jnp, np
from fdtdx.core.physics.curl import curl_E, curl_H

_, arr, _, config = build(5, 1, "x")
path = "tests/data/direct_cpml.bin"
shutil.copyfile(holo/"profiling/fdtd_M_full_case.bin", path)
data = np.memmap(path, np.float32, "r+", offset=12, shape=(48,80,80,600))
profiles = [x[:, :1, :1, :] for x in (arr.alpha, arr.kappa, arr.sigma)]
for curl, axis in ((curl_H, 2), (curl_E, 5)):
    @jax.jit
    def probe(field, psi, alpha, kappa, sigma):
        return curl(config, field, psi, alpha, kappa, sigma, True)[1][1,0,0]
    for idx, offset in enumerate((18,24)):
        ramp = jnp.broadcast_to(jnp.arange(602, dtype=jnp.float32), (3,3,3,602))
        memory = jnp.full((6,1,1,600), idx, dtype=jnp.float32)
        a = np.asarray(probe(ramp*(1-idx), memory, *profiles))
        b = data[offset+axis,0,0]
        d = np.abs(a-b)
        print(axis, offset, "array_equal", np.array_equal(a,b), "max_abs", d.max(),
              "max_rel", (d/(np.abs(a)+1e-30)).max(), "nonzero", np.count_nonzero(d))
        data[offset+axis] = a
data.flush()

simulate, arr, mask, _ = build(5, 1, "x", material_probe=True)
inv = np.asarray(jax.jit(simulate)(arr, mask))
old = data[36:39]
d = np.abs(inv - old)
print("inv_eps", np.array_equal(np.broadcast_to(inv, old.shape), old), d.max(), (d/np.abs(inv)).max(), np.count_nonzero(d))
data.flush()
