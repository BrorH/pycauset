def test_vector_dot_a_matrix():
    # v.dot(M) raised (it took vectors only); NumPy's ndarray.dot is v @ M.
    x = np.array([1.0, 2.0, 3.0])
    m = np.arange(9.0).reshape(3, 3)
    np.testing.assert_array_equal(to_np(pc.vector(x).dot(pc.matrix(m))), x.dot(m))
