import pycauset as pc, numpy as np
v = pc.vector(np.zeros(0))
print(v.mean(), np.mean(np.zeros(0)))
try: print(v.mean(axis=0))
except Exception as e: print("mean(axis=0):", type(e).__name__, e)
try: print(pc.vector(np.zeros(0, np.int32)).mean(axis=-1))
except Exception as e: print("int32 mean(axis=-1):", type(e).__name__, e)
