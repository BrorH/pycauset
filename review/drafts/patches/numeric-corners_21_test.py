@pytest.mark.parametrize("dt", ["float16", "complex_float16"])
@pytest.mark.parametrize("vdt", [np.int32, np.int64, np.uint32, np.float64])
def test_half_structured_matrix_times_a_wide_vector_is_computed_in_double(dt, vdt):
    # A float16 / complex_float16 structured matrix @ a float64 or 32 / 64-bit integer vector is
    # float64 / complex128 (NumPy's dtype), but the half kernel read the vector in single
    # precision: 2**24 + 1 came out 2**24 (the dense class was right).
    big = 2**24 + 1
    x = pc.vector(np.array([3, big], vdt))
    S = pc.SymmetricMatrix(2, dtype=dt)
    S[0, 1] = 1.0
    T = pc.TriangularMatrix(2, dtype=dt)
    T[0, 1] = 1.0
    assert to_np(S @ x).tolist() == [big, 3]
    assert to_np(x @ S).tolist() == [big, 3]
    assert to_np(T @ x).tolist() == [big, 0]
    assert to_np(x @ T).tolist() == [0, 3]
    assert (S @ pc.vector(np.array([3, 100], np.int8))).dtype == dt  # a half result keeps the half kernel
