import numpy as np, pycauset as pc
a = np.array([[0.5 + 0j]]); M = pc.matrix(a)
V = (2 + 0j) * M
print("export", np.asarray(V).tolist(), " -V", np.asarray(-V).tolist(), np.signbit(np.asarray(-V).imag).tolist(), " numpy -(export)", (-np.asarray(V)).tolist(), np.signbit((-np.asarray(V)).imag).tolist())
