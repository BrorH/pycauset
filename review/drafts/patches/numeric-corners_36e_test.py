def test_infinity_norm_of_an_empty_vector():
    # NumPy 2.4: the inf norm of an empty vector is 0.0 (it raised "norm: empty vector"); -inf
    # raises, NumPy's minimum of nothing.
    e = pc.vector(np.zeros(0))
    assert pc.norm(e, np.inf) == np.linalg.norm(np.zeros(0), np.inf) == 0.0
    with pytest.raises(ValueError):
        pc.norm(e, -np.inf)
