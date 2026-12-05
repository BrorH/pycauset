

def test_block_integer_results_do_not_wrap():
    # A block result's dtype was resolved from the operands' dtypes before evaluation and the
    # result was exported and cast as an operand in it, while the engine widens an integer
    # result by its values (DType System §5.1): int8 blocks of 100 exported B + B as -56, B * 3
    # as 44, B @ B as 64; -U of uint8 200 as 56; the 9th power of a block chain(100) was wrong
    # in its elements too (the 8th, evaluated in int64, went into the next product as int32).
    b = pc.matrix(np.full((2, 2), 100, np.int8))
    B = pc.matrix(((b, b), (b, b)))
    for got, want in ((B + B, 200), (B * B, 10000), (B * 3, 300), (B @ B, 40000), (-(B + B), -200)):
        out = to_np(got)
        assert (out == want).all() and got[3, 3] == want
        assert out.dtype == np.dtype(got.dtype)  # evaluated: the grid reports its blocks' dtype
    U = pc.matrix(((pc.matrix(np.full((2, 2), 200, np.uint8)),),))
    assert (to_np(-U) == -200).all() and (to_np(U + U) == 400).all()
    c = np.triu(np.ones((100, 100), bool), 1)
    BC = pc.matrix(((pc.causal_matrix(c),),))
    X = BC
    for _ in range(8):
        X = X @ BC
    want = np.linalg.matrix_power(c.astype(np.int64), 9)  # largest entry 157,366,449,604
    assert np.array_equal(to_np(X), want) and X[0, 99] == want[0, 99]
    # Float leaves are still cast to the grid's dtype: a float32 leaf beside an int32 one (a
    # float64 grid) computes in float64 (skipping that cast made the result float32: 2**31 + 2
    # exported as 2**31).
    f, i = np.ones((2, 2), np.float32), np.full((2, 2), 2**30 + 1, np.int32)
    F = pc.matrix(((pc.matrix(f), pc.matrix(i)),))
    assert np.array_equal(to_np(F + F), 2 * np.hstack([f.astype(np.float64), i.astype(np.float64)]))
