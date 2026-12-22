"""Compare the exported CSV to the complex64 expression in HOLO."""
import argparse
import subprocess
import tempfile
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]
exe = root/"build/bic_transmission"


def check(directory, name, bars, empty, pol, inputs=None):
    index = int(pol == "y")
    ref = np.abs(bars[:,index]/empty[:,index])**2
    if inputs is None:
        inputs = directory/"bars", directory/"empty"
        bars.tofile(inputs[0])
        empty.tofile(inputs[1])
    out = directory/"result.csv"
    subprocess.run([exe, *inputs, pol, out], check=True)
    values = np.loadtxt(out, skiprows=1, delimiter=",")
    assert values.shape == (351,2)
    np.testing.assert_array_equal(values[:,0], np.arange(6150,6501)/10)
    actual = values[:,1].astype(np.float32)
    d = np.abs(actual-ref)
    print(name, pol, "array_equal", np.array_equal(ref,actual), "max_abs", d.max(),
          "max_rel", (d/(np.abs(ref)+1e-30)).max(), "nonzero", np.count_nonzero(d))
    assert ref.tobytes() == actual.tobytes()


def synthetic(directory):
    for seed in range(65,81):
        rng = np.random.default_rng(seed)
        bars, empty = rng.normal(size=(2,351,2,2)).astype(np.float32).view(np.complex64).reshape(2,351,2)
        bars[0] = 0
        empty[1:5] = np.array([1,1j,-2+2j,3-3j],np.complex64)[:,None]
        for pol in ("x","y"):
            check(directory, seed, bars, empty, pol)
    a, b, out = directory/"bars", directory/"empty", directory/"invalid.csv"
    for raw in (bytes(5616), bytes(5615), bytes(5617), np.full(1404,np.nan,np.float32).tobytes()):
        b.write_bytes(raw)
        assert subprocess.run([exe,a,b,"x",out],capture_output=True).returncode == 1
        assert not out.exists()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("side",type=int,choices=(40,80))
    side = parser.parse_args().side
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        synthetic(directory)
        names = [f"bic_{side}_{case}.bin" for case in ("bars","empty")]
        refs = [np.fromfile(root/"tests/data"/name,np.complex64).reshape(351,2) for name in names]
        inputs = [root/"build"/name for name in names]
        for ref, path in zip(refs,inputs,strict=True):
            assert ref.tobytes() == path.read_bytes()
        check(directory, side, *refs, "x", inputs)
