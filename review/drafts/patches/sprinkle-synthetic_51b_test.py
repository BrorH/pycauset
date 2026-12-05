

def test_synthetic_percolation_refuses_a_p_that_is_no_probability():
    # transitive_percolation(2, n) related every pair, p = -1 and p = nan none, without a word.
    import pycauset.synthetic as synthetic

    for p in (2, -0.5, float("nan")):
        with pytest.raises(ValueError, match="probability"):
            synthetic.transitive_percolation(p, 5, seed=1)
        with pytest.raises(ValueError, match="probability"):
            synthetic.random_dag_order(p, 5, seed=1)
    with pytest.raises(TypeError, match="real number"):
        synthetic.transitive_percolation("0.5", 5, seed=1)
    assert int(pc.sum(synthetic.transitive_percolation(1, 5, seed=1).C)) == 10
    assert int(pc.sum(synthetic.transitive_percolation(np.float32(0.0), 5, seed=1).C)) == 0
