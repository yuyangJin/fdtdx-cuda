"""Export all S, M, L or XL fields and monitor values using the upstream run_fdtd API."""
import math
import os
from pathlib import Path
import struct
import base64
import hashlib
from importlib.metadata import distribution
import sys
import time

root = Path(__file__).resolve().parents[1]
holo = Path(os.getenv("HOLO_ROOT", root.parent / "HOLO"))
dist = distribution("fdtdx")
rev = dist.version
if rev != "0.6.2":
    raise RuntimeError("HOLO baseline requires fdtdx 0.6.2")
for entry in dist.files:
    if entry.suffix == ".py" and entry.parts[0] == "fdtdx":
        digest = hashlib.sha256(entry.locate().read_bytes()).digest()
        if base64.urlsafe_b64encode(digest).decode().rstrip("=") != entry.hash.value:
            raise RuntimeError(f"Modified fdtdx file: {entry}")
sys.path.insert(0, str(holo / "solver_baseline"))
os.environ["JAX_PLATFORMS"] = "cuda"
os.environ["JAX_ENABLE_X64"] = "false"
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import fdtdx
import jax
import jax.numpy as jnp
import numpy as np

from common import LAY, S, pillar_fraction

EPS0, C0 = 8.8541878128e-12, 299_792_458.0


def build(dx_nm: float, cells: int, pol: str, *, source_context=False, material_probe=False, detector_context=False, interval=None, wavelengths_nm=None):
    wl, P, H = S["wavelength_nm"], S["period_nm"], S["pillar_height_nm"]
    n, k, nsub = S["n_pillar"], S["k_pillar"], S["n_substrate"]
    n1 = int(round(P / dx_nm)); dx = P / n1 * 1e-9; nx = n1 * cells
    hc = max(1, int(round(H * 1e-9 / dx)))
    g = lambda nm: int(round(nm * 1e-9 / dx))
    pml, air, sub = g(LAY["pml"]), g(LAY["air_above_pillar"]), g(LAY["substrate_below_pillar"])
    nz = 2 * pml + air + sub + hc
    z0 = pml + sub; z1 = z0 + hc
    z_src = z1 + int(round(LAY["source_above_pillar_frac_of_air"] * air))
    z_mon = z0 - int(round(LAY["monitor_below_interface_frac_of_substrate"] * sub))
    eps_r = n * n - k * k
    sigma = 2 * math.pi * C0 / (wl * 1e-9) * EPS0 * (2 * n * k)
    config = fdtdx.SimulationConfig(resolution=dx, time=LAY["sim_time_fs"] * 1e-15, dtype=jnp.float32,
                                    courant_factor=LAY["courant_factor"])
    objs, cons = [], []
    vol = fdtdx.SimulationVolume(partial_grid_shape=(nx, nx, nz), material=fdtdx.Material(permittivity=1.0))
    objs.append(vol)
    bcfg = fdtdx.BoundaryConfig.from_uniform_bound(thickness=pml, boundary_type="pml", override_types={
        "min_x": "periodic", "max_x": "periodic", "min_y": "periodic", "max_y": "periodic"})
    bounds, bc = fdtdx.boundary_objects_from_config(bcfg, vol); objs.extend(bounds.values()); cons.extend(bc)

    def slab(obj, zstart):
        objs.append(obj)
        cons.extend([obj.same_size(vol, axes=(0, 1)), obj.place_at_center(vol, axes=(0, 1)),
                     obj.set_grid_coordinates(axes=(2,), sides=("-",), coordinates=(zstart,))])

    slab(fdtdx.UniformMaterialObject(name="substrate", partial_grid_shape=(None, None, sub),
                                     material=fdtdx.Material(permittivity=nsub ** 2)), pml)
    # placeholder layer so the pillar material exists in the material table; the pattern is written below
    slab(fdtdx.UniformMaterialObject(name="pillar_layer", partial_grid_shape=(None, None, hc),
                                     material=fdtdx.Material(permittivity=eps_r, electric_conductivity=sigma)), z0)
    wave = fdtdx.WaveCharacter(wavelength=wl * 1e-9)
    pulse = fdtdx.GaussianPulseProfile(center_wave=wave, spectral_width=fdtdx.WaveCharacter(
        frequency=LAY["pulse_rel_bandwidth"] * wave.get_frequency()))
    slab(fdtdx.UniformPlaneSource(name="src", partial_grid_shape=(None, None, 1), wave_character=wave,
                                  temporal_profile=pulse, direction="-",
                                  fixed_E_polarization_vector=(1, 0, 0) if pol == "x" else (0, 1, 0)), z_src)
    waves = (wave,) if wavelengths_nm is None else tuple(
        fdtdx.WaveCharacter(wavelength=float(w)*1e-9) for w in wavelengths_nm)
    slab(fdtdx.PhasorDetector(name="ph", partial_grid_shape=(None, None, 1), wave_characters=waves,
                              components=("Ex", "Ey"), reduce_volume=True, exact_interpolation=True,
                              scaling_mode="pulse", plot=False), z_mon)
    key = jax.random.PRNGKey(0)
    placed, arrays, params, config, _ = fdtdx.place_objects(object_list=objs, config=config, constraints=cons, key=key)
    arrays, run_objs, _ = fdtdx.apply_params(arrays, placed, params, key)
    arrays = fdtdx.extend_material_to_pml(objects=run_objs, arrays=arrays)
    if detector_context:
        return run_objs.forward_detectors[0], config
    if source_context:
        return run_objs.sources[0], arrays
    inv_p = jnp.asarray(1.0 / eps_r, config.dtype); inv_a = jnp.asarray(1.0, config.dtype)
    sig = jnp.asarray(sigma * dx, config.dtype)

    def simulate(arr, mxy, stop=None):
        m = mxy[None, :, :, None]
        inv = jnp.broadcast_to(inv_a + m * (inv_p - inv_a), (arr.inv_permittivities.shape[0], nx, nx, hc))
        arr = arr.at["inv_permittivities"].set(arr.inv_permittivities.at[:, :, :, z0:z1].set(inv))
        if arr.electric_conductivity is not None:                     # only allocated when k > 0
            cond = jnp.broadcast_to(m * sig, (arr.electric_conductivity.shape[0], nx, nx, hc))
            arr = arr.at["electric_conductivity"].set(arr.electric_conductivity.at[:, :, :, z0:z1].set(cond))
        if material_probe:
            return arr.inv_permittivities
        if interval is None:
            _, out = fdtdx.run_fdtd(arrays=arr, objects=run_objs, config=config, key=key, stopping_condition=stop, show_progress=False)
        else:
            from fdtdx.fdtd.fdtd import custom_fdtd_forward
            begin, end = interval
            _, out = custom_fdtd_forward(arrays=arr, objects=run_objs, config=config, key=key,
                                         reset_container=begin == 0, record_detectors=True,
                                         start_time=begin, end_time=end, show_progress=False)
        f = out.fields
        phasor = out.detector_states["ph"]["phasor"][0]
        return f.E, f.H, f.psi_E, f.psi_H, phasor[0] if wavelengths_nm is None else phasor

    return simulate, arrays, jnp.asarray(pillar_fraction(n1, 8, cells), dtype=config.dtype), config


if __name__ == "__main__":
    assert Path(fdtdx.__file__).resolve() == dist.locate_file("fdtdx/__init__.py").resolve()
    print(rev, fdtdx.__file__, jax.__version__, jax.devices())
    pol = os.environ.get("FDTD_POL", "x")
    assert pol in ("x", "y")
    size = os.environ.get("FDTD_SIZE", "m")
    dx, shape, steps = {"m": (5, (80,80,600), 16784), "s": (10, (40,40,300), 8392),
                        "l": (2.5, (160,160,1200), 33568), "xl": (10, (320,320,300), 8392)}[size]
    suffix = "_y" if pol == "y" else ""
    folder = Path(os.environ.get("FDTD_REF_DIR", root / "tests/data"))
    if sys.argv[1:] == ["--empty-reference"]:
        if folder.resolve().name != "empty":
            raise ValueError("empty reference requires a separate empty/ directory")
        S["pillar_wx_nm"] = S["pillar_wy_nm"] = 0.
        print("empty_reference=True")
    elif sys.argv[1:]:
        raise ValueError("unknown reference options")
    folder.mkdir(parents=True, exist_ok=True)
    def checkpoint(t):
        return folder / f"segment_{size}{suffix}_{t}.bin"

    begin = int(os.environ.get("FDTD_BEGIN", 0))
    end = int(os.environ.get("FDTD_END", steps))
    if not 0 <= begin < end <= steps:
        raise ValueError("invalid reference interval")
    interval = None if (begin, end) == (0, steps) else (begin, end)
    simulate, arrays, mask, config = build(dx, 8 if size == "xl" else 1, pol, interval=interval)
    if begin:
        fields = arrays.fields
        with checkpoint(begin).open("rb") as stream:
            assert struct.unpack("3i", stream.read(12)) == shape
            for name in ("E", "H", "psi_E", "psi_H"):
                field = getattr(fields, name)
                data = np.fromfile(stream, np.float32, field.size).reshape(field.shape)
                fields = fields.aset(name, jnp.asarray(data))
            ph = arrays.detector_states["ph"]["phasor"]
            data = np.fromfile(stream, np.complex64, 2).reshape(ph.shape)
            assert not stream.read(1)
        arrays = arrays.aset("fields", fields)
        arrays = arrays.aset("detector_states", {"ph": {"phasor": jnp.asarray(data)}})
    print("interval", begin, end)
    print("shape", shape, "steps", config.time_steps_total, "dt", config.time_step_duration)
    assert config.time_steps_total == steps
    jax.block_until_ready((arrays, mask))
    start = time.perf_counter()
    fn = jax.jit(simulate).lower(arrays, mask).compile()
    print("compile_s", time.perf_counter() - start)
    start = time.perf_counter()
    result = jax.block_until_ready(fn(arrays, mask))
    print("run_s", time.perf_counter() - start, "phasor", result[-1])
    dest = checkpoint(end) if interval else folder / f"upstream_{size}{suffix}.bin"
    temporary = dest.with_suffix(f".{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        stream.write(struct.pack("3i", *shape))
        for x, count in zip(result, (3, 3, 6, 6, 2), strict=True):
            a = np.asarray(x)
            if x is result[-1]:
                assert a.size == count and a.dtype == np.complex64
            else:
                assert a.shape == (count, *shape) and a.dtype == np.float32
            a.tofile(stream)
    temporary.replace(dest)
