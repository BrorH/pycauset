

def test_a_causal_set_from_a_matrix_refuses_a_density():
    # CausalSet(matrix=C3, density=4.0) drew a Poisson n and compared it with the matrix ("shape
    # (3, 3) does not match n (2)"), or accepted it when the draw happened to be 3.
    C3 = pc.causal_matrix(np.triu(np.ones((3, 3), bool), 1))
    with pytest.raises(ValueError, match="density applies to sprinkling"):
        pc.CausalSet(matrix=C3, density=4.0)
