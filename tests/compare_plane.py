"""Compare a compact uniform plane against the original fdtdx source samples."""
import subprocess
import numpy as np

samples = subprocess.check_output(["build/plane_samples"])
actual = np.frombuffer(samples,np.float32).reshape(2,16784,3)
ref = np.memmap("tests/data/direct_source_16784.bin",np.float32,mode="r",offset=20,
                shape=(2,16784,3,6400))[:,:,:,0]
for a,b in zip(ref,actual):
    d = np.abs(a-b)
    print("array_equal",np.array_equal(a,b),"max_abs",d.max(),"max_rel",
          (d/(np.abs(a)+1e-30)).max(),"nonzero",np.count_nonzero(d))
    print([(int(i),a[i,j],b[i,j]) for i,j in np.argwhere(d)[:4]])
assert np.array_equal(ref,actual)
