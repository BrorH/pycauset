def test_written_lazy_views_of_a_causal_matrix_compare_and_combine():
    # A write into a lazy view over causal bits (K = 3 * C; K[0, 1] = 5) makes it a packed copy;
    # the tile reader still called it bulk-readable by its class, so comparisons, any / all(axis)
    # and bitwise operations with it raised "a bulk-readable operand could not be read".
    C = pc.causal_matrix(np.triu(np.ones((4, 4), bool), 1))
    for make in (lambda: 3 * C, lambda: 2.5 * C, lambda: C + C.T, lambda: C - C.T,
                 lambda: C + pc.identity(4, dtype="int8")):
        K = make()
        K[0, 1] = 5
        a = to_np(K)
        assert to_np(K < 4).tolist() == (a < 4).tolist()
        assert to_np(K == 3).tolist() == (a == 3).tolist()
        assert to_np(K.any(axis=0)).tolist() == a.any(axis=0).tolist()
        assert to_np(K.all(axis=1)).tolist() == a.all(axis=1).tolist()
        if a.dtype.kind == "i":
            assert to_np(K | 1).tolist() == (a | 1).tolist()
            assert to_np(K & K).tolist() == (a & a).tolist()
