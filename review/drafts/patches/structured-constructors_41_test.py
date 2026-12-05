def test_structured_constructors_read_the_mirrored_half_of_a_structured_input():
    # pc.symmetric / antisymmetric / hermitian compared a structured input with its transpose
    # read through the transposed flag, which the symmetric family and C +- C.T do not read
    # (their transpose is a factor and a conjugation): the mirrored half was read as a copy of
    # the stored half. pc.symmetric(0.5 * (C - C.T)) returned a SymmetricMatrix;
    # pc.hermitian(0.5j * (C - C.T)) and pc.antisymmetric(C - C.T) were refused.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = pc.causet(n=5, seed=1).C
        d = c - c.T
        big = pc.causet(n=400, seed=2).C  # more rows than one block of the check
        k = np.array([[0.0, 2.0, -1.0], [-2.0, 0.0, 3.0], [1.0, -3.0, 0.0]])
        h = np.array([[1.0, 2 + 1j], [2 - 1j, 3.0]])
        s = np.array([[1.0, 2.0], [2.0, 3.0]])
        inputs = [d, 0.5 * d, 0.5j * d, c + c.T, pc.materialize(d), big - big.T, big + big.T,
                  pc.antisymmetric(k), pc.antisymmetric(k).T, pc.hermitian(h), pc.hermitian(h).T,
                  pc.hermitian(h).conj(), pc.symmetric(s), pc.symmetric(s.astype(np.complex128)) * 1j]
        for x in inputs:
            v = to_np(x)  # small integers, halves and imaginary units: NumPy's checks are exact
            for f, holds, cls in ((pc.symmetric, np.array_equal(v, v.T), pc.SymmetricMatrix),
                                  (pc.antisymmetric, np.array_equal(v, -v.T), pc.AntiSymmetricMatrix),
                                  (pc.hermitian, np.array_equal(v, v.conj().T), pc.HermitianMatrix)):
                if not holds:
                    with pytest.raises(ValueError):
                        f(x)
                    continue
                got = f(x)
                assert type(got) is cls, (f.__name__, x)
                assert f is pc.hermitian or got.dtype == x.dtype, (f.__name__, x)
                np.testing.assert_array_equal(to_np(got), v)
    with pytest.raises(ValueError, match="not symmetric"):
        pc.symmetric(0.5 * d)
