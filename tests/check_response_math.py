"""Isolate the complex64 quotient, phase, and two different power precisions."""
from pathlib import Path
import subprocess
import sys
import numpy as np
from check_pillar_response import metrics

rng = np.random.default_rng(72)
data = rng.normal(size=(100000,2,2,2)).astype(np.float32).view(np.complex64).reshape(-1,2,2)
data[0,0] = 0
data[1:5,1] = np.array([1,1j,1-1j,-1-1j],np.complex64)[:,None]
out = np.frombuffer(subprocess.check_output([Path(sys.argv[1]).resolve()],input=data.tobytes()),
                    np.float64).reshape(-1,2,3)
ref = np.array([[list(metrics(a,b,i).values()) for i in range(2)] for a,b in data])
for i, key in enumerate(("T_rel","phase_rad","cross_rel")):
    x,y = ref[:,:,i], out[:,:,i]
    delta = np.abs(x-y)
    print(key,"array_equal",np.array_equal(x,y),"max_abs",delta.max(),
          "max_rel",(delta/(np.abs(x)+1e-30)).max(),"nonzero",np.count_nonzero(delta))
    for j,k in np.argwhere(x!=y)[:3]:
        print(j,k,data[j],x[j,k],y[j,k])
assert ref.tobytes() == out.tobytes()
