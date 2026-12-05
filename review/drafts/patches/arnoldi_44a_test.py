

def test_eigvals_arnoldi_zero_triangular_and_argument_checks():
    # The zero matrix (n >= 3, dense or the closure 0.5 * (C - C.T) of an antichain) raised
    # "TridiagEigen: eigen decomposition failed": the Krylov start A v0 / ||A v0|| was 0 / 0. The
    # causal matrix (strictly triangular, every eigenvalue 0) gave "converged" values of modulus
    # 0.09-6.4, eigenvalues of matrices within about 1e-15 ||C|| of it; a triangular matrix's
    # eigenvalues are its diagonal (an inf or nan off it still raises, as NumPy). k = 2.5 and "2"
    # were truncated / parsed, and tol <= 0 or nan ran every restart to "did not converge".
    import pycauset.synthetic as synthetic

    for n in (3, 30):
        w = to_np(pc.eigvals_arnoldi(pc.zeros((n, n)), 2))
        assert w.shape == (2,) and np.all(w == 0)
    for n in (3, 50):
        c = synthetic.antichain(n).C
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            d = 0.5 * (c - c.T)
        w = to_np(pc.eigvals_arnoldi(d, 1))
        assert w.shape == (1,) and np.all(w == 0)
    c = pc.causet(n=500, seed=2).C
    for a in (c, c.T):
        w = to_np(pc.eigvals_arnoldi(a, 2))
        assert w.shape == (2,) and np.all(w == 0)
    t, ref = _tri(40, "float64", True, 3)
    d = np.diag(ref)
    got = to_np(pc.eigvals_arnoldi(t, 5))
    np.testing.assert_array_equal(got, d[np.argsort(-np.abs(d), kind="stable")][:5].astype(complex))
    t[0, 5] = float("nan")
    with pytest.raises(RuntimeError):
        pc.eigvals_arnoldi(t, 2)
    s = pc.matrix(np.add.outer(np.arange(20.0), np.arange(20.0)))
    for k in (2.5, "2"):
        with pytest.raises(TypeError):
            pc.eigvals_arnoldi(s, k)
    with pytest.raises(TypeError):
        pc.eigvals_arnoldi(s, 2, 10.5)
    for tol in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="tol"):
            pc.eigvals_arnoldi(s, 2, tol=tol)
