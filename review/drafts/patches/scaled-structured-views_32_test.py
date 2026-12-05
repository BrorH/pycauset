

@pytest.mark.filterwarnings("ignore::pycauset.PyCausetDTypeWarning")
def test_antisymmetric_times_symmetric_of_two_dtypes_keeps_a_zero_diagonal():
    # A * S (antisymmetric times symmetric) is antisymmetric, its diagonal a structural zero.
    # With two different float or complex dtypes and inf or nan on S's diagonal it raised
    # "Diagonal of an antisymmetric matrix must be zero" (0 * inf = nan written through set());
    # one dtype gave the zero.
    pairs = (("float32", "float64"), ("float64", "float32"), ("float16", "float64"), ("float64", "float64"),
             ("complex64", "complex128"), ("float64", "complex128"), ("complex128", "complex128"))
    for adt, sdt in pairs:
        for d in (np.inf, np.nan):
            A = pc.AntiSymmetricMatrix(3, dtype=adt)
            A[0, 1] = 1.0
            A[1, 2] = -2.0
            S = pc.SymmetricMatrix(3, dtype=sdt)
            S[0, 0] = d
            S[0, 1] = 2.0
            S[1, 2] = 0.5
            S[2, 2] = 3.0
            with np.errstate(invalid="ignore"):
                want = to_np(A).astype(np.complex128) * to_np(S).astype(np.complex128)
            np.fill_diagonal(want, 0.0)
            for R in (A * S, S * A):
                assert isinstance(R, pc.AntiSymmetricMatrix), (adt, sdt)
                np.testing.assert_array_equal(to_np(R).astype(np.complex128), want, err_msg=f"{adt} {sdt} {d}")
