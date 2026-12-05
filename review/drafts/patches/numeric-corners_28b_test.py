@pytest.mark.xfail(strict=True, reason="VERIFY 28b open: a non-finite factor carried through the matrix product")
def test_matrix_product_of_a_matrix_times_inf_is_numpys():
    # The general product carries an operand's factor ((s A) @ B is computed as s (A @ B)); with
    # s = inf and a zero element of A, NumPy's product of the logical values is nan (0 * inf) and
    # the carried factor gives inf.
    a = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 0.0]])
    with np.errstate(invalid="ignore"):
        want = (a * np.inf) @ np.ones((3, 2))
    np.testing.assert_array_equal(to_np((pc.matrix(a) * np.inf) @ pc.matrix(np.ones((3, 2)))), want)
