"""A structural zero times anything is 0: A * s with s infinite or nan keeps a triangle, diagonal,
identity, antisymmetric or causal matrix's class, so its unstored part reads 0 (not NumPy's
0 * inf = nan). The product's class keeps it; there is no patch after the kernels."""
import pycauset as pc

import numpy as np
import pytest

SCALARS = [np.inf, -np.inf, np.nan, complex(np.inf, 1), complex(0, np.inf), np.float32(np.inf)]



@pytest.mark.parametrize("s", SCALARS, ids=repr)
@pytest.mark.parametrize("dt", ["int32", "float32", "float64", "complex_float64"])
def test_unstored_part_stays_zero(s, dt):
    T = pc.TriangularMatrix(4, dtype=dt)
    T[0, 1], T[1, 3], T[2, 2] = 2, 3, 0  # a stored zero on the diagonal too
    D = pc.diag(pc.vector(np.array([1.0, 2.0, 0.0])).astype(dt))
    C = pc.causal_matrix(np.triu(np.ones((5, 5), bool), 1))
    for M, unstored in ((T, np.tril(np.ones((4, 4), bool), -1)), (T.T, np.triu(np.ones((4, 4), bool), 1)),
                        (D, ~np.eye(3, dtype=bool)), (pc.identity(3) * 2, ~np.eye(3, dtype=bool)),
                        (C, np.tril(np.ones((5, 5), bool))),
                        # rectangular identities of another dtype (review of PR 611: a dense route
                        # for them would have only the deleted patch to give its zeros)
                        (pc.identity((3, 2), dtype="int32"), ~np.eye(3, 2, dtype=bool)),
                        (pc.identity((2, 3), dtype="int8"), ~np.eye(2, 3, dtype=bool))):
        r = M * s
        assert type(r).__name__ != "DenseMatrix"
        v = np.asarray(r)
        assert (v[unstored] == 0).all()
