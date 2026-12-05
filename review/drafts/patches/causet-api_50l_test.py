

def test_past_and_future_are_not_held_to_the_export_ceiling():
    # Under set_export_max_bytes(10), past(5) of a 40-element set raised MemoryError advising
    # "pass allow_huge=True via pycauset.to_numpy(...)", which past cannot take. A row or column is
    # O(n), as layers() and longest_chain(), which never were.
    c = pc.causet(n=40, seed=1)
    C = to_np(c.C)
    pc.set_export_max_bytes(10)
    try:
        np.testing.assert_array_equal(c.past(5), np.flatnonzero(C[:, 5]))
        np.testing.assert_array_equal(c.future(5), np.flatnonzero(C[5, :]))
        np.testing.assert_array_equal(c.interval(0, 39), np.intersect1d(np.flatnonzero(C[0]), np.flatnonzero(C[:, 39])))
    finally:
        pc.set_export_max_bytes(None)
