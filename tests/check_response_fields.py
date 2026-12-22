"""Independently regenerate the four full states for one pillar response."""
import argparse
import os
from pathlib import Path
import struct
import subprocess
import tempfile

# The reference always sees a single GPU. Restore the Slurm allocation only
# in the child process that runs the independent CUDA implementation.
cuda_env = os.environ.copy()
if "CUDA_VISIBLE_DEVICES" in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0]

from original_m import S, build, jax, jnp, np, root
from check_pillar_widths import check
from check_pillar_response import compare, metrics


def run(size, widths, dual=False):
    dx, cells = {"s":(10,1), "m":(5,1), "xl":(10,8)}[size]
    side = int(400/dx)*cells
    with tempfile.TemporaryDirectory() as directory:
        prefix = str(Path(directory)/"sample")
        opts = ["--dual-gpu"] if dual else []
        if widths:
            S["pillar_wx_nm"], S["pillar_wy_nm"] = widths
            opts += ["--width-nm",*map(str,widths)]
        subprocess.run([root/"build/fdtd_step_kernel","--pillar-response-"+size,prefix,*opts],check=True,env=cuda_env)
        reference = {}
        for i, pol in enumerate("xy"):
            simulate, arrays, mask, config = build(dx,cells,pol)
            fn = jax.jit(simulate)
            phasors = []
            for suffix, material in (("",mask),(".empty",jnp.zeros_like(mask))):
                output = prefix+"."+pol+suffix
                print(size,pol,suffix,config.time_steps_total,widths)
                result = jax.block_until_ready(fn(arrays,material))
                with open(output,"rb") as f:
                    assert struct.unpack("3i",f.read(12)) == (side,side,int(3000/dx))
                    for label, field in zip(("E","H","psi_E","psi_H"),result[:4],strict=True):
                        ref = np.asarray(field)
                        check(label,ref,np.fromfile(f,np.float32,ref.size).reshape(ref.shape))
                    assert not f.read(1)
                phasors.append(np.asarray(result[-1]).reshape(2))
                check("phasor",phasors[-1],np.fromfile(output+".phasor",np.complex64))
            reference[pol] = metrics(*phasors,i)
        compare(reference,prefix)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("size",choices=("s","m","xl"))
    ap.add_argument("--width-nm",type=float,nargs=2)
    ap.add_argument("--dual-gpu",action="store_true")
    args = ap.parse_args()
    run(args.size,args.width_nm,args.dual_gpu)
