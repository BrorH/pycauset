

def test_skew_eigenvalues_order_and_pairs():
    # eigvals_skew / eig_skew promised "exact pairs, +i first": the pairs agree to rounding,
    # and a repeated pair comes out +i, +i, -i, -i (equal magnitudes, +i first).
    j = np.array([[0.0, 1.0], [-1.0, 0.0]])
    w = to_np(pc.eigvals_skew(pc.matrix(np.kron(np.eye(2), j)), 4))
    np.testing.assert_allclose(w, [1j, 1j, -1j, -1j], atol=1e-14)
    assert np.all(w.real == 0)
    x = np.random.default_rng(1).standard_normal((31, 31))
    w = to_np(pc.eigvals_skew(pc.matrix(x - x.T), 31))
    assert np.all(w.real == 0) and np.all(w.imag[0:30:2] > 0)
    np.testing.assert_allclose(w[0:30:2], -w[1:30:2], atol=1e-13 * np.abs(w).max())
