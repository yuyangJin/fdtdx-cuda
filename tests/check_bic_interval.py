"""Check an absolute BIC endpoint against the upstream interval reference."""
import argparse
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]


def compare(label, ref, out):
    assert ref.shape == out.shape and ref.dtype == out.dtype
    d = np.abs(ref-out)
    print(label, "array_equal", np.array_equal(ref,out), "max_abs", d.max(),
          "max_rel", (d/(np.abs(ref)+1e-30)).max(), "nonzero", np.count_nonzero(d))
    assert ref.tobytes() == out.tobytes()


def run(side, case, end):
    mode = "--bic-s" if side == 40 else "--bic-m"
    opts = ["--empty"] if case == "empty" else []
    reference = root/f"tests/data/bic_{side}_{case}_{end}.npz"
    with np.load(reference) as ref, tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)/"state"
        subprocess.run([root/"build/fdtd_step_kernel",mode,out,"x","--steps",str(end),*opts],check=True)
        with out.open("rb") as f:
            assert struct.unpack("3i",f.read(12)) == (side,side,27*side//4)
            for key in ("E","H","psi_E","psi_H"):
                field = ref[key]
                compare(key,field,np.fromfile(f,np.float32,field.size).reshape(field.shape))
            assert not f.read(1)
        compare("phasor",ref["phasor"],np.fromfile(str(out)+".phasor",np.complex64).reshape(351,2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("side",type=int,choices=(40,80))
    parser.add_argument("case",choices=("bars","empty"))
    parser.add_argument("end",type=int)
    args = parser.parse_args()
    run(args.side,args.case,args.end)
