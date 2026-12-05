

def test_causet_takes_validate_as_causal_set_does():
    # pc.causet is "the same as pycauset.CausalSet(...)" but refused validate=False.
    M = np.zeros((3, 3), bool)
    M[0, 1] = M[1, 2] = True  # not transitive
    c = pc.causet(matrix=pc.causal_matrix(M), validate=False)
    assert len(c) == 3
    with pytest.raises(ValueError, match="not transitive"):
        pc.causet(matrix=pc.causal_matrix(M))
