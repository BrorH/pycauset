"""ldexp with a Python int exponent: NumPy's integer loop (the docs test: pc.ldexp(v, 3) was
refused, the 3 read as float64, the matrix's kind)."""
import pycauset as pc

import numpy as np
import pytest


@pytest.mark.parametrize("dt", ["float16", "float32", "float64"])
@pytest.mark.parametrize("e", [3, -2, 0, 1000, -1100])
def test_python_int_exponent(dt, e):
    a = np.array([1.0, 2.0, -0.5, 3.0], dt)
    got = pc.ldexp(pc.vector(a), e)
    want = np.ldexp(a, e)
    assert got.dtype == want.dtype.name
    np.testing.assert_array_equal(np.asarray(got), want)
    np.testing.assert_array_equal(np.asarray(np.ldexp(pc.matrix(a.reshape(2, 2)), e)), want.reshape(2, 2))


def test_numpy_int_and_float_exponents_unchanged():
    v = pc.vector([1.0, 2.0])
    np.testing.assert_array_equal(np.asarray(pc.ldexp(v, np.int32(3))), [8.0, 16.0])
    with pytest.raises(TypeError):
        pc.ldexp(v, 3.0)
    with pytest.raises(TypeError):
        pc.ldexp(v, np.float64(3))


def test_python_int_past_int64_raises():
    with pytest.raises(OverflowError):
        pc.ldexp(pc.vector([1.0]), 2**70)


def test_a_complex_operand_is_refused_before_the_exponent():
    # NumPy has no complex loop: TypeError, even for an exponent past int64.
    for e in (3, 2**70):
        with pytest.raises(TypeError):
            pc.ldexp(pc.vector(np.array([1 + 1j])), e)
