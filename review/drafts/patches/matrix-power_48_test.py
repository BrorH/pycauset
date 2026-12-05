def test_matrix_power_exact_when_only_an_intermediate_power_passes_64_bits():
    # matrix_power squared through matmul, whose exact integer products raised OverflowError when
    # an intermediate power passed 64 bits although the result fits: C^32 of a 70-element chain
    # holds binom(68, 31) ~ 2.8e19 at its corner, while C^68 is at most 68 and C^70 is zero.
    import math

    from pycauset import synthetic

    n = 70

    def chain_power(k):  # exact: the chains of k steps from i to j in a total order
        return np.array([[math.comb(j - i - 1, k - 1) if j - i >= k else 0 for j in range(n)]
                         for i in range(n)], dtype=object)

    C = synthetic.chain(n).C
    for k in (42, 48, 60, 68, 69, 70, 100):
        P = pc.matrix_power(C, k)
        assert isinstance(P, pc.TriangularMatrix)
        np.testing.assert_array_equal(to_np(P).astype(object), chain_power(k))
    with pytest.raises(OverflowError):
        pc.matrix_power(C, 29)  # binom(68, 28) ~ 1.0e19 passes int64, the path counts' dtype
    U = pc.matrix(np.triu(np.ones((n, n), np.uint8), 1))  # unsigned: uint64 holds up to 2^64 - 1
    P = pc.matrix_power(U, 40)  # binom(68, 39) ~ 1.4e19
    assert P.dtype == "uint64"
    np.testing.assert_array_equal(to_np(P).astype(object), chain_power(40))
    # A dense non-negative matrix that is not nilpotent, past the bound: exact against object ints.
    rng = np.random.default_rng(0)
    A = np.triu(rng.integers(0, 3, size=(12, 12)), 1) + np.eye(12, dtype=np.int64)
    exact = np.linalg.matrix_power(A.astype(object), 20)
    np.testing.assert_array_equal(to_np(pc.matrix_power(pc.matrix(A), 20)).astype(object), exact)
