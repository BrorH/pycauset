import pycauset as pc, numpy as np
a = np.array([[complex(1, np.inf), complex(np.nan, 0)]]); M = pc.matrix(a)
for f in [1, 1.0, -1, 1 + 0j, 2]:
    print(repr(f), "pc", np.asarray(M * f).tolist(), " numpy", (a * f).tolist())
b = np.array([[1 + 1j]]); B = pc.matrix(b)
print("3.0 * (B * (-inf+0j))", np.asarray(3.0 * (B * complex(-np.inf, 0))).tolist(), " numpy", (3.0 * (b * complex(-np.inf, 0))).tolist(), " export of the view", np.asarray(B * complex(-np.inf, 0)).tolist())
