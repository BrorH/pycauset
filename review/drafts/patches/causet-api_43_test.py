

def test_coordinates_take_element_indices():
    # coordinates(indices) dropped an index out of range ([0, 7, 1] on 5 elements gave 2 rows),
    # truncated 0.9 to 0, read a bool mask as indices 1 / 0, refused -1 with the binding's
    # "incompatible function arguments", and gave shape (0,) for no rows.
    c = pc.causet(n=5, seed=1)
    X = c.coordinates()
    for bad in ([5], [0, 7, 1]):
        with pytest.raises(IndexError, match="out of range"):
            c.coordinates(bad)
    for bad in ([0.9], np.array([True, False, True, False, True])):
        with pytest.raises(TypeError, match="integer index"):
            c.coordinates(bad)
    np.testing.assert_array_equal(c.coordinates([-1, 0]), X[[4, 0]])
    np.testing.assert_array_equal(c.coordinates(np.array([2, 3])), X[2:4])
    assert c.coordinates([]).shape == (0, 2)
    assert pc.causet(n=0, seed=1, spacetime=pc.spacetime.MinkowskiDiamond(4)).coordinates().shape == (0, 4)
