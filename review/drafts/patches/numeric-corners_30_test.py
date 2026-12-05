@pytest.mark.parametrize("dt", ["float16", "complex_float16"])
def test_half_precision_slices_take_arrays_and_matrices_of_other_dtypes(dt):
    # pybind11 has no NumPy type for the half elements: every ndarray (and every matrix of another
    # dtype, which goes through one) assigned into a slice of a float16 / complex_float16 matrix
    # raised "NumPy type info missing for struct pycauset::float16_t".
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        M = pc.zeros((2, 3), dtype=dt)
        M[:, :] = np.arange(6, dtype=np.float32).reshape(2, 3) + 0.5
        M[1] = np.array([1.25, -2.5, 65504.0])
        M[0, 1:] = pc.matrix(np.array([[7.0, 8.0]]))
        M[:, 0] = np.array([3, 4], np.int64)
        want = np.arange(6, dtype=np.float64).reshape(2, 3) + 0.5
        want[1] = [1.25, -2.5, 65504.0]
        want[0, 1:] = [7.0, 8.0]
        want[:, 0] = [3, 4]
        assert to_np(M).tolist() == want.tolist()
        if dt == "float16":
            M[0, :] = np.array([0.1, 0.2, 0.3])  # NumPy's rounding to half
            assert to_np(M)[0].tolist() == np.array([0.1, 0.2, 0.3]).astype(np.float16).tolist()
        else:
            M[0, :] = np.array([1 + 2j, 0.5j, -3])
            assert to_np(M)[0].tolist() == [1 + 2j, 0.5j, -3]
