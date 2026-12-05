

def test_pinv_cutoff_is_numpys_rtol_none_not_its_default():
    # pinv's page said "NumPy's default cutoff"; PyCauset's cutoff is max(m, n) * eps * max(s),
    # NumPy's pinv(a, rtol=None). NumPy 2.4's default (rcond=1e-15) keeps the round-off singular
    # values of this rank-2 float32 matrix and gives entries near 6e8.
    rng = np.random.default_rng(0)
    u = rng.standard_normal((6, 2)).astype(np.float32)
    a = (u @ u.T).astype(np.float32)
    p = to_np(pc.pinv(pc.matrix(a)))
    np.testing.assert_allclose(p, np.linalg.pinv(a, rtol=None), rtol=1e-2, atol=1e-3)
    assert np.abs(p).max() < 1.0


def test_qr_signs_real_as_numpy_complex_up_to_a_row_sign():
    # qr's page said "with NumPy's signs": true for real input; for complex input a row of R
    # (with Q's matching column) can be -1 times NumPy's (the last row of some 2 x 2 Hermitian
    # matrices); Q R = a always.
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(2, 5))
        x = rng.standard_normal((n, n))
        for m in (x, x @ x.T):
            q, r = (to_np(t) for t in pc.qr(pc.matrix(m)))
            qn, rn = np.linalg.qr(m)
            np.testing.assert_allclose(r, rn, atol=1e-10)
            np.testing.assert_allclose(q, qn, atol=1e-10)
        z = x + 1j * rng.standard_normal((n, n))
        for m in (z, z @ z.conj().T):
            q, r = (to_np(t) for t in pc.qr(pc.matrix(m)))
            rn = np.linalg.qr(m)[1]
            s = np.diagonal(r) / np.diagonal(rn)
            np.testing.assert_allclose(np.abs(s), 1, atol=1e-10)
            np.testing.assert_allclose(s.imag, 0, atol=1e-10)
            np.testing.assert_allclose(s[:, None] * rn, r, atol=1e-9 * np.abs(rn).max())
            np.testing.assert_allclose(q @ r, m, atol=1e-9 * np.abs(m).max())
