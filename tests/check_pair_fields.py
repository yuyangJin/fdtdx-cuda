"""Validate both complete S simulations in one process against original fdtdx."""
import argparse
import struct
import subprocess
import tempfile
from pathlib import Path

from original_bic import BIC, bic_fraction, context, jax, jnp, np, root
from check_pillar_widths import check


def run(pol, tilt):
    fn, arrays, _, _ = context(40, pol=pol, interval=None)
    fn = jax.jit(fn)
    before = BIC["structure"]["tilt_deg"]
    try:
        BIC["structure"]["tilt_deg"] = tilt
        mask = bic_fraction(40)
    finally:
        BIC["structure"]["tilt_deg"] = before
    with tempfile.TemporaryDirectory() as directory:
        prefix = Path(directory)/"pair"
        subprocess.run([root/"build/fdtd_step_kernel", "--bic-pair-s", prefix, pol,
                        "--tilt-deg", str(tilt)], check=True)
        spectra = {}
        for name, material in (("bars",mask), ("empty",np.zeros_like(mask))):
            print("S 104900 steps",name,pol,tilt)
            result = jax.block_until_ready(fn(arrays,jnp.asarray(material)))
            with prefix.with_suffix("."+name).open("rb") as f:
                assert struct.unpack("3i",f.read(12)) == (40,40,270)
                for key, field in zip(("E","H","psi_E","psi_H"),result[:4],strict=True):
                    ref = np.asarray(field)
                    check(key,ref,np.fromfile(f,np.float32,ref.size).reshape(ref.shape))
                assert not f.read(1)
            ref = np.asarray(result[-1])
            check("phasor",ref,np.fromfile(prefix.with_suffix("."+name+".phasor"),
                                           np.complex64).reshape(351,2))
            spectra[name] = ref[:,int(pol == "y")]
        values = np.loadtxt(prefix.with_suffix(".csv"),skiprows=1,delimiter=",")
        check("wavelength",np.arange(6150,6501)/10,values[:,0])
        check("T_rel",np.abs(spectra["bars"]/spectra["empty"])**2,values[:,1].astype(np.float32))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pol",choices=("x","y"))
    parser.add_argument("tilt",type=float)
    args = parser.parse_args()
    run(args.pol,args.tilt)
