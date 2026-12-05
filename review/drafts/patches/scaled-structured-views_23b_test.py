

def test_a_scaled_causal_matrix_reads_its_empty_triangle_as_zero_under_an_infinite_factor():
    # A lazily scaled causal matrix (0.5 * C, a view over C's bits) times inf or nan read nan at
    # M[i, j] of its empty triangle and diagonal (the stored 0 times the factor) where export
    # gives 0, the structural zero of every triangle (ViewValue.hpp's structural_zero).
    n = 6
    C = pc.causet(n, seed=3).C
    c = to_np(C).astype(np.float64)
    strict = np.triu(np.ones((n, n), dtype=bool), 1)
    for M, m, stored in ((0.5 * C, 0.5 * c, strict), ((0.5 * C).T, (0.5 * c).T, strict.T)):
        for f in (np.inf, -np.inf, np.nan):
            with np.errstate(invalid="ignore"):
                want = np.where(stored, m * f, m * np.copysign(1.0, f))
            X = M * f
            for got in (to_np(X), np.array([[X[i, j] for j in range(n)] for i in range(n)])):
                np.testing.assert_array_equal(got, want)
                np.testing.assert_array_equal(np.signbit(got), np.signbit(want))
