

def test_block_grids_with_empty_blocks():
    # A block column's width 0 meant "not yet seen": a 2 x 0 block above a 2 x 3 one passed as
    # a column of width 3 (element reads then raised); a grid with an empty block row was
    # accepted and its transpose refused ("block widths must be positive"); a refinement
    # looked up an empty last block past the end of the grid (IndexError in G @ G.T).
    a = np.arange(6.0).reshape(2, 3)
    z, t = pc.matrix(np.zeros((2, 0))), pc.matrix(a)
    with pytest.raises(ValueError, match="inconsistent widths"):
        pc.matrix(((z, t), (t, t)))
    G = pc.matrix(((z, t),))
    assert G.shape == (2, 3) and G[1, 0] == 3.0
    np.testing.assert_array_equal(to_np(G.T @ G), a.T @ a)
    e = pc.matrix(np.zeros((0, 2)))
    Y = pc.matrix(((e,), (pc.matrix(np.ones((2, 2))),)))
    np.testing.assert_array_equal(to_np(Y @ Y.T), np.full((2, 2), 2.0))
    W = pc.matrix(((t, z), (pc.matrix(np.zeros((0, 3))), pc.matrix(np.zeros((0, 0))))))  # empty last row and column
    assert W.shape == (2, 3)
    np.testing.assert_array_equal(to_np(W @ W.T), a @ a.T)
    np.testing.assert_array_equal(to_np(pc.matrix(a) @ W.T), a @ a.T)
    np.testing.assert_array_equal(to_np(W + W), 2 * a)
    with pytest.raises(ValueError, match="at least one row and one column"):
        pc.matrix(((e,),))
