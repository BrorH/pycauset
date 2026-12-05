def test_materialize_of_a_vector():
    # pc.materialize's page takes a matrix or a vector; a vector raised pybind's "incompatible
    # function arguments".
    x = np.array([1.0, 2.0, 3.0])
    v = pc.vector(x)
    w = pc.materialize(2 * v)
    assert type(w) is type(v) and w.scalar == 1 and to_np(w).tolist() == (2 * x).tolist()
    assert to_np(pc.materialize((2 * v).T)).tolist() == [(2 * x).tolist()]
    assert pc.materialize(v) is v
