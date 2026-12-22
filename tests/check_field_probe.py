"""Use installed, hash-checked fdtdx as the independent field probe oracle."""
from functools import partial
from types import SimpleNamespace
import os
from pathlib import Path
import struct
import subprocess
import tempfile

from original_m import jax, jnp, np, root
from fdtdx.objects.detectors.field import FieldDetector
from fdtdx.objects.detectors.energy import EnergyDetector
from fdtdx.objects.detectors.poynting_flux import PoyntingFluxDetector
from fdtdx.config import SimulationConfig
from fdtdx.core.misc import pad_fields
from fdtdx.core.physics.metrics import compute_energy, compute_poynting_flux
from fdtdx.core.physics.curl import curl_E, curl_H, interpolate_fields


def pad(f):
    return pad_fields(f, (True, True, False))


@jax.jit
def align(e, h, prev):
    return interpolate_fields(pad(e), pad((prev+h)/2))


@jax.jit
def metrics(fields, ie, im):
    e, h = fields[:3], fields[3:]
    return jnp.concatenate((compute_energy(e,h,ie,im)[None],compute_poynting_flux(e,h)))


# Compile each original update independently, as the extra concatenation of
# unrelated detectors inside a jit can change the reduction order.
@partial(jax.jit, static_argnums=3)
def detector(fields, ie, im, index):
    cls, key, shape = (
        (FieldDetector, "fields", (1,6)),
        (EnergyDetector, "energy", (1,)),
        (PoyntingFluxDetector, "poynting_flux", (1,3)),
        (PoyntingFluxDetector, "poynting_flux", (1,1)),
    )[index]
    surface = index == 3
    d = SimpleNamespace(grid_slice=(slice(None),slice(None),slice(-1 if surface else None,None)),
                        components=("Ex","Ey","Ez","Hx","Hy","Hz"),
                        reduce_volume=True, as_slices=False, keep_all_components=not surface,
                        direction="-" if surface else "+", propagation_axis=2,
                        _time_step_to_arr_idx=jnp.array([0]))
    state = {key: jnp.zeros(shape, dtype=jnp.float32)}
    return cls.update(d, 0, fields[:3], fields[3:], state, ie, im)[key]


def reduced_samples(fields, ie, im):
    outputs = [np.asarray(detector(fields, ie, im, i)).ravel() for i in range(4)]
    return np.concatenate(outputs[:3]), outputs[3]


def snapshots(data):
    config = SimulationConfig(resolution=5e-9, time=1e-15, dtype=jnp.float32, courant_factor=.99)
    c = np.float32(config.courant_number)
    e, h = jnp.asarray(data[:3]), jnp.asarray(data[3:6])
    zero = jnp.zeros_like(data[:6])
    one = jnp.ones_like(zero)
    for end in range(1, 6):
        prev = h
        dh, _ = curl_H(config,pad(h),zero,zero,one,zero,False)
        e = e+(c*dh)*data[36:39]
        de, _ = curl_E(config,pad(e),zero,zero,one,zero,False)
        h = h-(c*de)*data[39:42]
        if end in (2,3,5):
            aligned = np.concatenate(align(e,h,prev))
            yield end, aligned, np.concatenate((e,h))


def check(shape, dense, tmp):
    rng = np.random.default_rng(80+sum(shape))
    data = np.zeros((48,*shape), np.float32)
    data[:6] = rng.normal(size=data[:6].shape)
    data[24:42] = 1
    if dense:
        data[36:42] = rng.uniform(.25,1,data[36:42].shape)
    else:
        data[36:39,:,:,::2] = .25
    binary = tmp/"case"
    binary.write_bytes(struct.pack("3i",*shape)+data.tobytes())
    refs = list(snapshots(data))
    for mode in ("graph","stream"):
        subprocess.run([root/"build/field_probe",binary,tmp/"out",mode],check=True)
        with (tmp/"out").open("rb") as f:
            histories = {key: [] for key in ("top","reduced","surface","raw")}
            for end, aligned, raw in refs:
                values = np.asarray(metrics(aligned,data[36:39],data[39:42]))
                raw_values = np.asarray(metrics(raw,data[36:39],data[39:42]))
                eager = np.asarray(compute_energy(jnp.asarray(aligned[:3]),jnp.asarray(aligned[3:]),
                                                  jnp.asarray(data[36:39]),jnp.asarray(data[39:42])))
                assert eager.tobytes() == values[0].tobytes(), "device energy differs between eager and JIT"
                mixed = np.array([raw[0,-1,-1,0], *raw_values[[0,2],-1,-1,0]])
                full, surface = reduced_samples(aligned,data[36:39],data[39:42])
                for name, ref in (("top",aligned[[0,1,5],:,:,-1:]), ("all",aligned),
                                  ("point",aligned[[2,3,4],-1,-1,0]), ("raw",raw),
                                  ("metrics",values), ("negative_z",-values[3:,:,:, -1:]),
                                  ("mixed",mixed), ("eager",eager),
                                  ("reduced",np.asarray(full)), ("surface",np.asarray(surface))):
                    if name in histories:
                        histories[name].append(ref)
                    actual = np.fromfile(f,np.float32,ref.size).reshape(ref.shape)
                    diff = np.abs(actual-ref)
                    print(shape,mode,end,name,"array_equal",np.array_equal(ref,actual),
                          "max_abs",diff.max(),"max_rel",(diff/(np.abs(ref)+1.e-30)).max(),
                          "nonzero",np.count_nonzero(diff),flush=True)
                    if name in ("reduced","surface") and ref.tobytes() != actual.tobytes():
                        print(actual,ref)
                    if name == "metrics" and ref.tobytes() != actual.tobytes():
                        print("component mismatches", (ref!=actual).reshape(4,-1).sum(axis=1))
                    assert ref.tobytes() == actual.tobytes()
            for name, frames in histories.items():
                ref = np.stack(frames)
                actual = np.fromfile(f,np.float32,ref.size).reshape(ref.shape)
                diff = np.abs(actual-ref)
                print(shape,mode,"history",name,"array_equal",np.array_equal(ref,actual),
                      "max_abs",diff.max(),"max_rel",(diff/(np.abs(ref)+1.e-30)).max(),
                      "nonzero",np.count_nonzero(diff),flush=True)
                assert ref.tobytes() == actual.tobytes()
            assert not f.read(1)


if __name__ == "__main__":
    print("job",os.environ["SLURM_JOB_ID"],jax.devices(),flush=True)
    with tempfile.TemporaryDirectory() as folder:
        for shape, dense in [((1,1,1),False), ((3,7,11),True), ((17,5,19),False),
                             ((40,40,300),False), ((80,80,17),True)]:
            check(shape,dense,Path(folder))
