import pycauset as pc, numpy as np
rng = np.random.default_rng(0)
a = rng.standard_normal((129, 129)); b = rng.standard_normal((129, 129))
A = pc.matrix(a); B = pc.matrix(b); out = {}
for t in (1, 2, 4):
    pc.set_num_threads(t); out[t] = np.asarray(A @ B).copy()
print("elements differing from 1 thread: 2 threads", int((out[2] != out[1]).sum()), " 4 threads", int((out[4] != out[1]).sum()))
