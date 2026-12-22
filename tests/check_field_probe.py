"""Use installed, hash-checked fdtdx as the independent field probe oracle."""
import os
from pathlib import Path
import struct
import subprocess
import tempfile

from original_m import jax, jnp, np, root
from fdtdx.config import SimulationConfig
from fdtdx.core.misc import pad_fields
from fdtdx.core.physics.curl import curl_E, curl_H, interpolate_fields


def pad(f):
    return pad_fields(f, (True, True, False))


@jax.jit
def align(e, h, prev):
    return interpolate_fields(pad(e), pad((prev+h)/2))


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
            for end, aligned, raw in refs:
                for name, ref in (("top",aligned[[0,1,5],:,:,-1:]), ("all",aligned),
                                  ("point",aligned[[2,3,4],-1,-1,0]), ("raw",raw)):
                    actual = np.fromfile(f,np.float32,ref.size).reshape(ref.shape)
                    diff = np.abs(actual-ref)
                    print(shape,mode,end,name,"array_equal",np.array_equal(ref,actual),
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
