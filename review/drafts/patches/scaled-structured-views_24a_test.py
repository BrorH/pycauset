

def test_a_refused_write_into_a_scaled_view_leaves_the_view_unchanged():
    # A write into a view folds the view's factor into the storage first. The factor was
    # cleared before the values were rewritten, so a viewed value the class refuses (a
    # Hermitian view's diagonal (inf + 0j) * -2 = -inf + nan j; a skew-Hermitian one's under an
    # inf factor) raised half way and the view had lost its factor: its values changed though
    # the write failed. Every value is now checked before the first is written.
    H = pc.HermitianMatrix(2)
    H[:, :] = np.array([[np.inf, 2 + 1j], [2 - 1j, 3]])
    H2 = pc.HermitianMatrix(2)
    H2[:, :] = np.array([[1, 2 + 1j], [2 - 1j, 3]])
    K = pc.SkewHermitianMatrix(2)
    K[0, 1] = 1 + 1j
    K[0, 0] = 1j
    for V, value in ((-2.0 * H, 1 + 1j), (H2 * np.inf, 1 + 1j), (K * np.inf, 5.0)):
        before, factor = to_np(V), V.scalar
        with pytest.raises(ValueError, match="cannot write into this view"):
            V[0, 1] = value
        assert V.scalar == factor
        np.testing.assert_array_equal(to_np(V), before)
    # A view the class can hold is folded and written as before.
    V = -2.0 * H2
    V[0, 1] = 1 + 1j
    np.testing.assert_array_equal(to_np(V), [[-2, 1 + 1j], [1 - 1j, -6]])
