from _h import *
# antisymmetric * symmetric of DIFFERENT float dtypes raises when the symmetric diagonal holds inf/nan
# (same dtypes work and keep the documented structural zero).
for adt, sdt in [("float64", "float64"), ("float32", "float64"), ("float64", "float32"), ("float16", "float64")]:
    A = pc.AntiSymmetricMatrix(2, dtype=adt); A[0, 1] = 1.0
    S = pc.SymmetricMatrix(2, dtype=sdt); S[0, 0] = np.inf; S[0, 1] = 2.0; S[1, 1] = 3.0
    show("AntiSymmetric[%s] * Symmetric[%s] (diag inf)" % (adt, sdt), lambda: A * S)
    S2 = pc.SymmetricMatrix(2, dtype=sdt); S2[0, 0] = 1.0; S2[0, 1] = 2.0
    show("   same, finite diagonal", lambda: A * S2)
