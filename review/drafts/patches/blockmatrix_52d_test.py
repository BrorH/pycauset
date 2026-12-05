

def test_every_function_refuses_a_block_matrix_alike():
    # svd, svdvals, solve and lstsq densified a BlockMatrix through np.asarray while the other
    # functions refuse it (it may be larger than RAM); outer, cross and vecdot flattened it.
    a, o = pc.matrix(np.eye(2) * 2), pc.matrix(np.zeros((2, 2)))
    B = pc.matrix(((a, o), (o, a)))
    I4, b = pc.matrix(np.eye(4)), pc.matrix(np.ones((4, 1)))
    for call in (lambda: pc.svd(B), lambda: pc.svdvals(B), lambda: pc.solve(B, b), lambda: pc.solve(I4, B),
                 lambda: pc.lstsq(B, b), lambda: pc.lstsq(I4, B)):
        with pytest.raises(TypeError, match="does not take a BlockMatrix"):
            call()
    for f in (pc.outer, pc.cross, pc.vecdot):
        with pytest.raises(TypeError, match="expected a vector"):
            f(B, B)
