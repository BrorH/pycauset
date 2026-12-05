@pytest.mark.parametrize("dt", ["float16", "complex_float16", "complex_float32", "complex_float64"])
def test_copy_and_astype_of_a_view_of_a_packed_class_keep_the_class(dt):
    # convert(Keep::Structure), behind copy(), materialize() and astype(), wrote the complex and
    # half-precision views of the packed classes out dense (2 * D of a complex diagonal, T.T of a
    # complex_float16 triangle, every view of a Hermitian matrix).
    D = pc.diag(pc.vector(np.array([1, 2, 3]))).astype(dt)
    T = pc.TriangularMatrix(3, dtype=dt)
    T[0, 1], T[1, 2] = 1, 3
    S = pc.SymmetricMatrix(3, dtype=dt)
    S[0, 1] = 1
    A = pc.AntiSymmetricMatrix(3, dtype=dt)
    A[0, 1] = 1
    mats = [D, T, S, A]
    if dt.startswith("complex"):
        H = pc.HermitianMatrix(3, dtype=dt)
        H[0, 1] = 1 + 1j
        mats.append(H)
    for X in mats:
        for Y in (2 * X, X.T, X.conj(), -X):
            for c in (Y.copy(), pc.materialize(Y), Y.astype(dt)):
                assert type(c) is type(Y) and str(c.dtype) == dt
                assert to_np(c).tolist() == to_np(Y).tolist()
    if dt.startswith("complex"):
        Y = 2 * D
        for other in ("complex_float16", "complex_float32", "complex_float64"):
            c = Y.astype(other)
            assert type(c) is type(Y) and str(c.dtype) == other
