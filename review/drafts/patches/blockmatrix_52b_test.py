

def test_block_indices_out_of_range_name_the_grid():
    # get_block / set_block out of range raised Python's "list index out of range".
    a = pc.matrix(np.eye(2))
    B = pc.matrix(((a, a), (a, a)))
    for r, c in ((5, 5), (2, 0), (0, -3)):
        with pytest.raises(IndexError, match="2 x 2 block grid"):
            B.get_block(r, c)
        with pytest.raises(IndexError, match="2 x 2 block grid"):
            B.set_block(r, c, a)
    assert B.get_block(-1, -1) is a
