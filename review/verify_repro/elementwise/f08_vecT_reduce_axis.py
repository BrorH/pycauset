import pycauset as pc, numpy as np
v = pc.vector([1.0, 2.0, 3.0]); r = np.array([[1.0, 2.0, 3.0]])
print(v.T.shape, "sum(axis=0):", v.T.sum(axis=0), "numpy:", r.sum(axis=0))
print("mean(axis=0):", v.T.mean(axis=0), "numpy:", r.mean(axis=0))
for f in ["sum", "mean", "any", "all"]:
    try: print(f, "(axis=1):", getattr(v.T, f)(axis=1))
    except Exception as e: print(f, "(axis=1):", type(e).__name__, e, "| numpy:", getattr(r, f)(axis=1))
