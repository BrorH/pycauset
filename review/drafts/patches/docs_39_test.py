

def test_eigvals_of_single_precision_input_is_solved_in_single_precision():
    # Accepted 2026-12-05: float32 input is solved in single precision (sgeev; NumPy solves in
    # double and rounds). The eig / eigvals pages now say so and name the cast for more digits.
    rng = np.random.default_rng(0)
    a = rng.standard_normal((120, 120)).astype(np.float32)
    ref = np.sort_complex(np.linalg.eigvals(a.astype(np.float64)))
    w32 = pc.eigvals(pc.matrix(a))
    w64 = pc.eigvals(pc.matrix(a).astype("float64"))
    assert w32.dtype == "complex_float32" and w64.dtype == "complex_float64"
    err32 = np.abs(np.sort_complex(to_np(w32).astype(complex)) - ref).max() / np.abs(ref).max()
    err64 = np.abs(np.sort_complex(to_np(w64)) - ref).max() / np.abs(ref).max()
    assert 1e-9 < err32 < 1e-4 and err64 < 1e-12
