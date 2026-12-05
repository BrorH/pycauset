

def test_a_causal_set_from_an_array_says_what_it_needs():
    # pc.causet(matrix=ndarray) and a list of lists said "Must provide either 'n' or 'density'".
    for bad in (np.triu(np.ones((3, 3), bool), 1), [[0, 1], [0, 0]]):
        with pytest.raises(TypeError, match="PyCauset matrix"):
            pc.causet(matrix=bad)
