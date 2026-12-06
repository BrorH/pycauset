import pycauset as pc, numpy as np
a = np.array([1.0, 2.0, 3.0]); v = pc.vector(a); w = pc.vector(a[::-1].copy())
for name, r in [("v + w.T", v + w.T), ("v * w.T", v * w.T), ("v < w.T", v < w.T), ("pc.add(v, w.T)", pc.add(v, w.T)), ("w.T + v", w.T + v)]:
    print(name, np.asarray(r).shape)
print("numpy (3,) + (1, 3):", (a + a[None, :]).shape)
