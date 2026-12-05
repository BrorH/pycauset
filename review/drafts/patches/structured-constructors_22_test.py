@pytest.mark.parametrize("dtype", ["int8", "int16", "int32", "int64"])
def test_antisymmetric_constructor_refuses_the_value_without_a_negative(dtype):
    # pc.antisymmetric(array) stored the dtype's most negative value (NumPy's wrapping -A finds
    # [[0, -128], [-128, 0]] antisymmetric in int8), which an element write refuses: the
    # mirrored element read -128 in an export and +128 in A - 1.
    low = np.iinfo(dtype).min
    a = np.array([[0, 1, low], [-1, 0, 2], [low, -2, 0]], dtype=dtype)
    for x in (a, pc.matrix(a)):
        with pytest.raises(OverflowError):
            pc.antisymmetric(x)
    b = a.copy()
    b[0, 2], b[2, 0] = low + 1, -(low + 1)
    np.testing.assert_array_equal(to_np(pc.antisymmetric(b)), b)
