import numpy as np, pycauset as pc
pc.set_num_threads(2)
M = pc.matrix(np.arange(9.0).reshape(3, 3))
for k in ("1", 1.7, -0.5):
    print(repr(k), "->", pc.to_numpy(pc.diagonal(M, k)).tolist(), pc.to_numpy(M.diagonal(k)).tolist())
