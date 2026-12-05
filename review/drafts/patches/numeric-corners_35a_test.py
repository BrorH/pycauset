def test_copy_of_a_bool_identity_and_unit_vector_keeps_bool():
    # copy() of a bool identity was `I * 1`: a DiagonalMatrix of int8 (a dense int8 matrix for a
    # rectangular one; a bool unit vector's copy an int8 vector).
    for shape in (3, (2, 3)):
        identity = pc.identity(shape, dtype="bool")
        c = identity.copy()
        assert type(c) is type(identity) and str(c.dtype) == "bool"
        assert to_np(c).tolist() == to_np(identity).tolist()
    u = pc.UnitVector(4, 1, dtype="bool")
    assert str(u.copy().dtype) == "bool" and to_np(u.copy()).tolist() == [False, True, False, False]
