

def test_synthetic_sizes_are_checked_in_words():
    # A negative size reached NumPy ("negative dimensions are not allowed"); product_order
    # truncated a float chain length (2.5 was 2).
    import pycauset.synthetic as synthetic

    makers = (synthetic.chain, synthetic.antichain, lambda n: synthetic.transitive_percolation(0.5, n, seed=1))
    for make in makers:
        with pytest.raises(ValueError, match="must not be negative"):
            make(-1)
        with pytest.raises(TypeError, match="integer"):
            make(2.5)
        assert make(0).n == 0
    with pytest.raises(ValueError, match="must not be negative"):
        synthetic.product_order([2, -1])
    with pytest.raises(TypeError, match="integer"):
        synthetic.product_order([2.5, 2])
    with pytest.raises(ValueError, match="must not be negative"):
        synthetic.poset([], n=-1)
