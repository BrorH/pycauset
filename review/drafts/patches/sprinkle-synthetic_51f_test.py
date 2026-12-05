

@pytest.mark.timed
def test_synthetic_generators_do_not_loop_over_pairs_in_python():
    # The random orders drew pair by pair in Python and closed with Floyd-Warshall (n dense
    # n x n passes); product_order compared every pair in Python: percolation at n = 1500 took
    # 2.4 s, product_order((40, 40)) 8 s, a 2,000-element poset chain 4 s. The draws are now row
    # by row (the same values), the closure runs over the direct relations, the grid is compared
    # a coordinate at a time.
    import time

    import pycauset.synthetic as synthetic

    n, p, seed = 120, 0.05, 11
    rng = np.random.default_rng(seed)
    closed = np.zeros((n, n), bool)
    for i in range(n):
        for j in range(i + 1, n):
            closed[i, j] = rng.random() < p
    for k in range(n):
        closed |= closed[:, k, None] & closed[None, k, :]
    assert np.array_equal(to_np(synthetic.transitive_percolation(p, n, seed=seed).C).astype(bool), closed)

    for make in (lambda: synthetic.transitive_percolation(0.02, 1500, seed=1),
                 lambda: synthetic.product_order((40, 40)),
                 lambda: synthetic.poset([(i, i + 1) for i in range(1999)])):
        start = time.perf_counter()
        c = make()
        assert time.perf_counter() - start < 1.0
    assert int(pc.sum(c.C)) == 2000 * 1999 // 2
