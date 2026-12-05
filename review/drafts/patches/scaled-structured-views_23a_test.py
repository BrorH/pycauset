

def test_rows_columns_and_slices_of_scaled_structured_views_read_structural_zeros_as_zero():
    # Rows, columns, slices, fancy indexing and iteration of a structured matrix under an inf or
    # nan factor read its structural zeros as nan (the stored 0 times the factor) where export
    # and M[i, j] give 0, and an antisymmetric view's diagonal as -0.0 under a negative factor
    # where they give +0.0; a principal window of an antisymmetric view under inf or nan raised
    # (its nan diagonal refused). Expected: NumPy's m * f where the class stores the element, a
    # structural zero 0 times the factor's sign (ViewValue.hpp's structural_zero), and +0.0 on
    # an antisymmetric diagonal.
    n = 4
    D = pc.DiagonalMatrix(n, dtype="float64")
    Dc = pc.DiagonalMatrix(n, dtype="complex128")
    T = pc.TriangularMatrix(n, dtype="float32", has_diagonal=True)
    A = pc.AntiSymmetricMatrix(n, dtype="float64")
    for i in range(n):
        D[i, i] = i + 1.0
        Dc[i, i] = complex(i + 1, 1)
        for j in range(i, n):
            T[i, j] = 1.0 + j
            if j > i:
                A[i, j] = 1.0 + i
    eye = np.eye(n, dtype=bool)
    upper = np.triu(np.ones((n, n), dtype=bool))
    cases = [(D, eye), (Dc, eye), (T, upper), (T.T, upper.T), (A, ~eye), (pc.identity(n), eye)]

    def same(x, y):  # the same values, nan where nan, the sign of a real zero included
        x, y = np.asarray(x), np.asarray(y)
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(np.signbit(x.real), np.signbit(y.real))

    for M, stored in cases:
        m = to_np(M)
        for f in (np.inf, -np.inf, np.nan, -2.0):
            g = f if np.isfinite(f) else np.copysign(1.0, f)
            with np.errstate(invalid="ignore"):
                want = np.where(stored, m * f, m * g)
            if M is A:
                np.fill_diagonal(want, 0.0)
            X = M * f
            same(to_np(X), want)
            same(np.array([[X[i, j] for j in range(n)] for i in range(n)], dtype=want.dtype), want)
            same(np.array([to_np(X[i]) for i in range(n)]), want)
            same(np.array([to_np(r) for r in X]), want)  # iteration: the rows
            same(np.array([to_np(X[:, j]) for j in range(n)]).T, want)
            same(to_np(X[0:2, 0:3]), want[0:2, 0:3])
            same(to_np(X[[0, 2], [1, 2]]), want[[0, 2], [1, 2]])
            # Principal windows keep the class; a computed structured result's zeros are +0.0.
            np.testing.assert_array_equal(to_np(X[1:3, 1:3]), want[1:3, 1:3])
            np.testing.assert_array_equal(to_np(X[::2, ::2]), want[::2, ::2])
