import numpy as np, pycauset as pc, os, warnings
warnings.simplefilter("ignore")
pc.set_num_threads(2)
rng = np.random.default_rng(5)
for dt in ["float16", "float64"]:
    U = pc.matrix(np.triu(rng.random((3,3)))).astype(dt)
    I = pc.identity(3, dtype=dt)
    print("11", dt, type(U).__name__, type(U+I).__name__, type(U-I).__name__, type(U*I).__name__, type(U+U.T).__name__)
from pycauset import AntiSymmetricMatrix
print("16 save", end=" "); d = "/tmp/claude-0/s/420303154837/scratchpad/testH/missing_dir_x"
M = pc.matrix(rng.random((2,2)))
try: pc.save(M, d + "/sub/x.pycauset"); print("created:", os.path.exists(d + "/sub/x.pycauset"))
except Exception as e: print(type(e).__name__, e)
print("9 reserve", pc.set_memory_reserve(None) if True else None)
