"""Compare all six scalar results and raw detector files with upstream."""
import json
import math
from pathlib import Path
import sys
import numpy as np


def metrics(sample, empty, i):
    t = complex(sample[i]/empty[i])
    return dict(T_rel=abs(t)**2, phase_rad=math.atan2(t.imag,t.real),
                cross_rel=float(abs(sample[1-i]/empty[i])**2))


def compare(ref, prefix):
    actual = json.loads(Path(str(prefix)+".json").read_text())["result"]
    for i, pol in enumerate("xy"):
        name = str(prefix)+"."+pol
        a, b = [np.fromfile(name+s,np.complex64) for s in (".phasor",".empty.phasor")]
        assert a.shape == b.shape == (2,)
        print(pol,"original",ref[pol],"cuda",actual[pol],"from_phasors",metrics(a,b,i),flush=True)
        for label, values in (("upstream",ref[pol]),("postprocess",metrics(a,b,i))):
            x, y = (np.array([v[k] for k in ("T_rel","phase_rad","cross_rel")],np.float64)
                    for v in (values,actual[pol]))
            delta = np.abs(x-y)
            print(pol,label,"array_equal",np.array_equal(x,y),"max_abs",delta.max(),
                  "max_rel",(delta/(np.abs(x)+1e-30)).max(),"nonzero",np.count_nonzero(delta))
            assert x.tobytes() == y.tobytes()


if __name__ == "__main__":
    assert sys.argv[1] == "compare"
    compare(json.loads(Path(sys.argv[2]).read_text())["result"],sys.argv[3])
