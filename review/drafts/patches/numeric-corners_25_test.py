def test_complex_order_with_a_nan_imaginary_part_is_numpys():
    # <, <=, >, >= of complex values with a nan imaginary part: the real parts decided
    # ((1 + nan j) < 2 was True); NumPy lets them decide only when neither imaginary part is nan.
    n = np.array([complex(np.inf, np.nan), complex(1, np.nan), complex(-5, np.nan), complex(2, np.nan), 3 + 0j, 2 + 1j])
    o = np.array([2, complex(2, np.nan), 1 + 0j, complex(2, np.nan), complex(1, np.nan), 2 + 0j])
    with np.errstate(invalid="ignore"):
        for op in (operator.lt, operator.le, operator.gt, operator.ge):
            assert to_np(op(pc.vector(n), 2)).tolist() == op(n, 2).tolist()
            assert to_np(op(pc.vector(n), pc.vector(o))).tolist() == op(n, o).tolist()
            a, b = n.reshape(2, 3), o.reshape(2, 3)
            assert to_np(op(pc.matrix(a), pc.matrix(b))).tolist() == op(a, b).tolist()
            c64 = a.astype(np.complex64)
            assert to_np(op(pc.matrix(c64), 2)).tolist() == op(c64, 2).tolist()
