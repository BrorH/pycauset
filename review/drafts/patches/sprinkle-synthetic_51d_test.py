

def test_product_order_of_no_chains_is_one_element():
    # product_order(()) raised NumPy's "multiple indices are not supported for 0d arrays"; the
    # empty product of chains is the one-element order.
    import pycauset.synthetic as synthetic

    one = synthetic.product_order(())
    assert one.n == 1 and int(pc.sum(one.C)) == 0
    grid = synthetic.product_order((2, 3, 2))
    points = list(np.ndindex(2, 3, 2))
    want = np.array([[a != b and all(x <= y for x, y in zip(a, b)) for b in points] for a in points])
    assert np.array_equal(to_np(grid.C).astype(bool), want)
