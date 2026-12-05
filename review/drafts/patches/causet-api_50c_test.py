

def test_a_seed_with_a_matrix_is_not_dropped():
    # CausalSet(matrix=C3, seed=5) dropped the seed (.seed None, no coordinates) without a word.
    C3 = pc.causal_matrix(np.triu(np.ones((3, 3), bool), 1))
    with pytest.raises(ValueError, match="spacetime"):
        pc.CausalSet(matrix=C3, seed=5)
    kept = pc.CausalSet(matrix=C3, seed=5, spacetime=pc.spacetime.MinkowskiDiamond(2))
    assert kept.seed == 5
