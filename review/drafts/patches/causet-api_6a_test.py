

def test_minkowski_diamond_takes_an_integer_dimension():
    # MinkowskiDiamond(2.5) was the 2-D diamond and MinkowskiDiamond('3') the 3-D one (int()).
    for bad in (2.5, "3", True):
        with pytest.raises(TypeError, match="dimension must be an integer"):
            pc.spacetime.MinkowskiDiamond(bad)
    assert pc.spacetime.MinkowskiDiamond(np.int64(3)).dimension() == 3
    with pytest.raises(ValueError, match=">= 2"):
        pc.spacetime.MinkowskiDiamond(1)
