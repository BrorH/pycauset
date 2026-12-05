

def test_a_causal_set_where_a_matrix_is_expected_says_so():
    # pc.eigvalsh(c) and pc.matrix_power(c, 2) said "matrix() expects 2-D input, got 0-D" (NumPy
    # made the CausalSet a 0-d object array).
    c = pc.causet(n=5, seed=1)
    for call in (lambda: pc.eigvalsh(c), lambda: pc.matrix_power(c, 2), lambda: pc.sum(c),
                 lambda: pc.trace(c)):
        with pytest.raises(TypeError, match="pass its causal matrix, c.C"):
            call()
