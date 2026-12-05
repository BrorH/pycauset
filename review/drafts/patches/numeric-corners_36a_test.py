def test_unary_plus_of_a_vector():
    # Matrices had unary +, vectors raised TypeError ("bad operand type for unary +").
    x = np.array([1.0, 2.0, 3.0])
    assert to_np(+pc.vector(x)).tolist() == x.tolist()
    assert str((+pc.vector(np.array([1, 2], np.int8))).dtype) == "int8"
    with pytest.raises(TypeError):
        +pc.vector(np.array([True, False]))  # NumPy 2: no `positive` for bool
