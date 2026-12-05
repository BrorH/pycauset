from _h import *
# float16 / complex_float16 structured matrix @ 32/64-bit integer vector: the result dtype is float64 / complex128
# (the documented rule: a float wide enough for the integers) but the values are computed in single precision.
big = 2**24 + 1          # 16777217: exact in float64, not in float32
v = pc.vector(np.array([big, big], dtype=np.int64))
for dt in ["float16", "complex_float16", "float32"]:
    S = pc.SymmetricMatrix(2, dtype=dt); S[0, 1] = 1.0
    D = pc.matrix(np.array([[0, 1.0], [1.0, 0]]), dtype=dt)
    show("Symmetric[%s] @ int64 vector  (expected [16777217, 16777217])" % dt, lambda: S @ v)
    show("Dense[%s]     @ int64 vector" % dt, lambda: D @ v)
T = pc.TriangularMatrix(2, dtype="float16"); T[0, 1] = 1.0
show("Triangular[float16] @ int32 vector (expected [16777217, 0])", lambda: T @ pc.vector(np.array([big, big], dtype=np.int32)))
show("numpy float16 @ int64", lambda: np.array([[0, 1.0], [1.0, 0]], np.float16) @ np.array([big, big], np.int64))
