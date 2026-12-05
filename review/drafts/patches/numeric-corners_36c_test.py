def test_matrix_times_a_row_vector_is_numpys_matmul():
    # A transposed vector is a (1, n) row, but M @ v.T ignored it: (3, 3) @ (1, 3) gave M @ v
    # (NumPy raises) and (3, 1) @ (1, 3) raised (NumPy: the 3 x 3 product).
    x = np.array([1.0, 2.0, 3.0])
    v = pc.vector(x)
    with pytest.raises(ValueError):
        pc.matrix(np.arange(9.0).reshape(3, 3)) @ v.T
    np.testing.assert_array_equal(to_np(pc.matrix(np.ones((3, 1))) @ v.T), np.ones((3, 1)) @ x[None, :])
