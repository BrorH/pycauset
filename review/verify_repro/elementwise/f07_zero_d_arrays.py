import pycauset as pc, numpy as np
v = pc.vector([1.0, 2.0]); M = pc.matrix([[1.0, 2.0]]); z = np.array(2.0)
for name, f in [("v * z", lambda: v * z), ("v + z", lambda: v + z), ("z + v", lambda: z + v), ("v < z", lambda: v < z),
                ("pc.add(v, z)", lambda: pc.add(v, z)), ("M < z", lambda: M < z), ("z == M", lambda: z == M), ("M * z", lambda: M * z)]:
    try: print(name, np.asarray(f()).tolist())
    except Exception as e: print(name, "->", type(e).__name__, e)
