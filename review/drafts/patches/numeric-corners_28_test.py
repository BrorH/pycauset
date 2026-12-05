@pytest.mark.parametrize("f", [np.inf, -np.inf, np.nan])
def test_real_matrix_times_inf_sums_along_an_axis_and_multiplies_a_vector(f):
    # M * inf is a view with the factor inf; composed with the vector's factor 1 as complex numbers
    # ((inf + 0j) * (1 + 0j) = inf + nan j) the matrix-vector product refused it as "a complex
    # factor on real storage": sum(axis), mean(axis) and M @ x raised. As a BLAS alpha it would
    # give inf where NumPy has nan (a zero element: 0 * inf).
    for a in (np.arange(1.0, 7.0).reshape(2, 3), np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 0.0]])):
        V = pc.matrix(a) * f
        with np.errstate(invalid="ignore"):
            want = a * f
            np.testing.assert_array_equal(to_np(V.sum(axis=1)), want.sum(axis=1))
            np.testing.assert_array_equal(to_np(V.sum(axis=0)), want.sum(axis=0))
            np.testing.assert_array_equal(to_np(V.mean(axis=0)), want.mean(axis=0))
            np.testing.assert_array_equal(to_np(V @ pc.vector(np.ones(3))), want @ np.ones(3))
            np.testing.assert_array_equal(to_np(pc.vector(np.ones(2)) @ V), np.ones(2) @ want)
            x = np.array([1.0, 0.0, 2.0])
            np.testing.assert_array_equal(to_np(pc.matrix(a) @ (pc.vector(x) * f)), a @ (x * f))
