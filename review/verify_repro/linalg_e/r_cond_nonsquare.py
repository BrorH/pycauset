import pycauset as pc, numpy as np
a = np.array([[1.0, 1.0, 2.0], [3.0, 5.0, 5.0]])
for p in (1, -1, np.inf, -np.inf, "fro", "nuc"):
    try: r = pc.cond(pc.matrix(a), p)
    except Exception as e: r = repr(e)
    try: s = np.linalg.cond(a, p)
    except Exception as e: s = repr(e)
    print("p=%-5s pc: %-6s numpy: %s" % (p, r, s))
