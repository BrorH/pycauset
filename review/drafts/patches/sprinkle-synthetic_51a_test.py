

def test_synthetic_random_orders_take_string_seeds_and_keep_them():
    # transitive_percolation / random_dag_order refused a string seed (pc.causet takes one:
    # "SeedSequence expects int") and the set did not keep its seed (c.seed was None), so a set
    # made without a seed could not be made again.
    import pycauset.synthetic as synthetic

    a = synthetic.transitive_percolation(0.3, 40, seed="run A")
    assert isinstance(a.seed, int) and f"seed={a.seed}" in repr(a)
    again = synthetic.transitive_percolation(0.3, 40, seed=a.seed)
    assert np.array_equal(to_np(a.C), to_np(again.C)) and again.seed == a.seed
    drawn = synthetic.random_dag_order(0.3, 40)
    assert np.array_equal(to_np(drawn.C), to_np(synthetic.random_dag_order(0.3, 40, seed=drawn.seed).C))
    assert synthetic.transitive_percolation(0.3, 40, seed=5).seed == 5
    with pytest.raises(ValueError, match=r"between 0 and 2\*\*64"):
        synthetic.transitive_percolation(0.3, 40, seed=-1)
    assert synthetic.chain(5).seed is None and synthetic.poset([(0, 1)]).seed is None
    # A NumPy integer is an integer seed (the generators took one before; pc.causet refused it).
    numpy_seeded = synthetic.transitive_percolation(0.3, 40, seed=np.int64(5))
    assert type(numpy_seeded.seed) is int and numpy_seeded.seed == 5
    assert np.array_equal(to_np(numpy_seeded.C), to_np(synthetic.transitive_percolation(0.3, 40, seed=5).C))
    assert np.array_equal(to_np(pc.causet(n=30, seed=np.uint64(5)).C), to_np(pc.causet(n=30, seed=5).C))
