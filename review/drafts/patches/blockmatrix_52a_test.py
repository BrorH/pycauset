

def test_a_grid_of_numpy_arrays_is_refused_in_words():
    # pc.matrix of a grid of 2-D NumPy arrays raised NumPy's "cannot reshape array of size 8
    # into shape (1,2)" (blocks of different sizes: "inhomogeneous shape"; beside a PyCauset
    # matrix: "mixes matrices and scalars"); a grid of 1 x 1 arrays was squeezed into a matrix.
    a = np.ones((2, 2))
    for grid in ([[a, a]], [[a, np.ones((2, 3))]], [[a, pc.matrix(a)]], [[np.ones((1, 1)), np.ones((1, 1))]]):
        with pytest.raises(TypeError, match="grid of NumPy arrays"):
            pc.matrix(grid)
    with pytest.raises(TypeError, match="1-D or 2-D"):
        pc.matrix([[np.ones(2), np.ones(2)]])
    assert np.array_equal(to_np(pc.matrix([[np.float64(1), np.int8(2)]])), [[1.0, 2.0]])  # NumPy scalars stay
