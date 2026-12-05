@pytest.mark.parametrize("dt, k, op, want", [
    (np.int16, -2147483649, operator.add, "int64"),
    (bool, -65536, operator.add, "int32"),
    (bool, 65536, operator.sub, "int32"),
    (bool, 256, lambda a, k: k + a, "int16"),
])
def test_an_empty_integer_operand_with_an_int_outside_its_dtype(dt, k, op, want):
    # The value bounds widen the result to the smallest dtype holding 0 op k (a Python int outside
    # the operand's dtype); for an empty operand the widening read its extremes, and the extremes
    # of nothing raised "zero-size array to reduction operation maximum which has no identity".
    for shape in ((0,), (0, 3)):
        e = op(pc.asarray(np.zeros(shape, dt)), k)
        assert to_np(e).shape == shape and str(e.dtype) == want
        assert str(op(pc.asarray(np.zeros((1,) + shape[1:], dt)), k).dtype) == want  # as one zero element
