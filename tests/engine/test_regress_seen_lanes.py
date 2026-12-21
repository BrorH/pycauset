"""catalog 603: all / any along axis 0 joined their row blocks' flag lanes with +."""
import pycauset as pc

import numpy as np
import pytest


@pytest.mark.parametrize("n", [600, 1031])
@pytest.mark.parametrize("fill", [0.0, 1.0])
def test_all_any_axis0_of_a_matrix_past_one_row_block(n, fill):
    a = np.full((n, n), fill)
    a[3, 5] = 1.0 - fill
    A = pc.matrix(a)
    for axis in (0, 1):
        assert np.array_equal(pc.to_numpy(A.all(axis=axis)), a.all(axis=axis))
        assert np.array_equal(pc.to_numpy(A.any(axis=axis)), a.any(axis=axis))
        assert np.array_equal(pc.to_numpy(A.T.all(axis=axis)), a.T.all(axis=axis))
