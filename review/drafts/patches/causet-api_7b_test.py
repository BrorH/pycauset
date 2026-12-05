

def test_matrix_power_takes_an_integer_exponent():
    # matrix_power(A, 0.5) raised "unsupported operand type(s) for &" from the squaring loop.
    A = pc.matrix([[1.0, 2.0], [3.0, 4.0]])
    for bad in (0.5, 2.0, "2"):
        with pytest.raises(TypeError, match="exponent must be an integer"):
            pc.matrix_power(A, bad)
    np.testing.assert_allclose(to_np(pc.matrix_power(A, np.int64(2))), np.linalg.matrix_power(to_np(A), 2))
