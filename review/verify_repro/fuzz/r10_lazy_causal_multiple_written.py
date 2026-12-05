from _h import *
# Writing an element into a lazy integer multiple of a causal matrix leaves an object on which
# comparisons, any/all(axis) and bitwise operations with a scalar raise RuntimeError.
C = pc.causal_matrix(np.triu(np.ones((3, 3), bool), 1))
K = 3 * C
show("K = 3*C", lambda: K)
show("K < 4   (before the write)", lambda: K < 4)
K[0, 1] = 5
show("K after K[0,1] = 5", lambda: K)
show("K < 4", lambda: K < 4)
show("K == 3", lambda: K == 3)
show("K.any(axis=0)", lambda: K.any(axis=0))
show("K.all(axis=1)", lambda: K.all(axis=1))
show("K | 1", lambda: K | 1)
show("K + K   (works)", lambda: K + K)
show("K.copy() < 4   (works)", lambda: K.copy() < 4)
