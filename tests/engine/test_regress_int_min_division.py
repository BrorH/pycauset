"""The signed minimum divided by -1 (hardware division traps there, SIGFPE): remainder, fmod and
divmod give NumPy's 0, floor division -x in a dtype that holds it (or OverflowError past
int64), for matrices and vectors, array and scalar divisors."""
import pycauset as pc

import numpy as np
import pytest


@pytest.mark.parametrize("dt", ["int8", "int16", "int32", "int64"])
@pytest.mark.parametrize("fn", ["remainder", "fmod"])
def test_minimum_by_minus_one_is_zero(dt, fn):
    lo = np.iinfo(dt).min
    a = np.array([[lo, lo + 1, -7, 7]], dt)
    b = np.array([[-1, -1, -1, 2]], dt)
    ref = getattr(np, fn)(a, b)
    for x, y in [(pc.matrix(a), pc.matrix(b)), (pc.matrix(a), -1), (pc.vector(a[0]), pc.vector(b[0]))]:
        r = np.asarray(getattr(pc, fn)(x, y))
        want = ref if not isinstance(y, int) else getattr(np, fn)(a, np.array(-1, dt))
        np.testing.assert_array_equal(r.reshape(want.shape), want)
    np.testing.assert_array_equal(np.asarray(pc.matrix(a) % -1), np.zeros_like(a))


def test_divmod_and_floor_divide_of_the_minimum():
    a = pc.matrix(np.array([[np.iinfo(np.int32).min, 9]], np.int32))
    q, r = divmod(a, -1)  # -min fits int64: the value bounds widen
    np.testing.assert_array_equal(np.asarray(r), [[0, 0]])
    np.testing.assert_array_equal(np.asarray(q), np.array([[2**31, -9]], np.int64))
    np.testing.assert_array_equal(np.asarray(a // -1), np.array([[2**31, -9]], np.int64))
    b = pc.matrix(np.array([[np.iinfo(np.int64).min, 9]], np.int64))
    np.testing.assert_array_equal(np.asarray(b % -1), [[0, 0]])
    with pytest.raises(OverflowError):  # -min is past int64 (PyCauset does not wrap)
        b // -1
    with pytest.raises(OverflowError):
        divmod(b, -1)
