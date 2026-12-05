

def test_a_causal_set_takes_a_bool_matrix_only():
    # CausalSet(matrix=M) accepted any matrix whose non-zeros formed an order and computed on its
    # values: relation_fraction() was 3.0 for 3 * C and -1.0 for -C; links() then raised an
    # internal "_transitive_reduction expects ..." TypeError, also for a dense bool order.
    C3 = pc.causal_matrix(np.triu(np.ones((3, 3), bool), 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pc.PyCausetDTypeWarning)
        valued = [3 * C3, C3 + C3, pc.matrix(-np.triu(np.ones((3, 3)), 1)),
                  pc.matrix(0.5 * np.triu(np.ones((3, 3)), 1))]
    for M in valued:
        for validate in (True, False):
            with pytest.raises(TypeError, match="dtype bool"):
                pc.CausalSet(matrix=M, validate=validate)
    c = pc.CausalSet(matrix=C3)
    assert c.relation_fraction() == 1.0 and int(c.links().sum()) == 2
    dense = pc.CausalSet(matrix=pc.matrix(np.triu(np.ones((3, 3), bool), 1)))
    assert dense.relation_fraction() == 1.0
    with pytest.raises(TypeError, match="time order"):
        dense.links()
