"""Regression tests of linear algebra: solvers, factorizations, norms, eigenvalues."""
from __future__ import annotations

import re
import time
import warnings

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import requires_lazy, to_np
from tests.engine._regress import _assert_eigenpairs, _topk_reference, _tri


@pytest.mark.parametrize("structure", ["dense", "triangular", "symmetric", "diagonal", "identity"])
def test_det_structure_rules_match_numpy(structure):
    rng = np.random.default_rng(3)
    a = rng.standard_normal((5, 5)) + 3 * np.eye(5)
    if structure == "triangular":
        a, m = np.triu(a), None
        m = pc.TriangularMatrix(5, dtype="float64", has_diagonal=True)
        pc._native._debug_fill(m, a)
    elif structure == "symmetric":
        a = a + a.T
        m = pc.symmetric(a)
    elif structure == "diagonal":
        a = np.diag(np.diag(a))
        m = pc.diag(np.diag(a))
    elif structure == "identity":
        a, m = np.eye(5), pc.IdentityMatrix(5)
    else:
        m = pc.matrix(a)
    for view, ref in ((m, a), (m.T * 2.5, a.T * 2.5)):
        assert pc.determinant(view) == pytest.approx(np.linalg.det(ref), rel=1e-10)
        s, ld = pc.slogdet(view)
        rs, rld = np.linalg.slogdet(ref)
        assert s == pytest.approx(rs) and ld == pytest.approx(rld, rel=1e-12)


def test_det_single_precision_like_numpy():
    a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    assert pc.determinant(pc.matrix(a)) == pytest.approx(float(np.linalg.det(a)), rel=1e-6)


def test_3_6_C10_skew_eigen_entries_check_their_input():
    """Review 3.6 C-10: eigvals_skew read one triangle of any input (a symmetric matrix gave
    imaginary eigenvalues), complex input was dropped or failed inside, 0 x 0 raised."""
    rng = np.random.default_rng(0)
    s = rng.standard_normal((6, 6))
    sym = pc.matrix(s + s.T)
    with pytest.raises(ValueError, match="skew-symmetric"):
        pc.eigvals_skew(sym, 3)
    with pytest.raises(ValueError, match="skew-symmetric"):
        pc.eig_skew(sym, 2)
    k = s - s.T
    mixed = pc.matrix(k + 1j * k)  # (real and imaginary parts: the solvers work in real arithmetic)
    with pytest.raises(TypeError, match="all real or all imaginary"):
        pc.eigvals_skew(mixed, 3)
    with pytest.raises(TypeError, match="all real or all imaginary"):
        pc.eigvals_arnoldi(mixed, 2, 4)
    w = np.asarray(pc.eigvals_skew(pc.matrix(k), 6))
    want = np.linalg.eigvals(k)
    assert np.allclose(np.sort(np.abs(w.imag)), np.sort(np.abs(want.imag)))
    assert np.asarray(pc.eigvals_skew(pc.matrix(np.zeros((0, 0))), 1)).shape == (0,)
    w0, v0 = pc.eig_skew(pc.matrix(np.zeros((0, 0))), 1)
    assert np.asarray(w0).shape == (0,) and np.asarray(v0).shape == (0, 0)


def test_singular_matrix_is_a_value_error():
    """NumPy raises LinAlgError (a ValueError) for a singular matrix; PyCauset raised RuntimeError."""
    z = pc.matrix(np.zeros((2, 2)))
    for f in (pc.inv, lambda m: pc.matrix_power(m, -1), lambda m: pc.solve(m, pc.matrix(np.ones((2, 1))))):
        with pytest.raises(ValueError, match="(?i)singular"):
            f(z)
    d = pc.DiagonalMatrix(2, dtype="float64")  # zero diagonal: the structure rule
    with pytest.raises(ValueError, match="singular"):
        pc.inv(d)
    with pytest.raises(np.linalg.LinAlgError):  # NumPy's own class
        pc.inv(z)
    with pytest.raises(np.linalg.LinAlgError, match="positive definite"):
        pc.cholesky(pc.matrix(-np.eye(2)))


def test_3_8_C7_invert_is_numpys_invert():
    """Review 3.8 C-7: pc.invert was the matrix inverse; NumPy's invert is element-wise NOT."""
    for a in (np.array([[1, 2], [3, 5]], np.int8), np.array([[True, False]])):
        np.testing.assert_array_equal(np.asarray(pc.invert(pc.matrix(a))), np.invert(a))
    m = np.array([[4.0, 7.0], [2.0, 6.0]])
    np.testing.assert_allclose(np.asarray(pc.inv(pc.matrix(m))), np.linalg.inv(m))
    assert not hasattr(pc.matrix(m), "inverse") and not hasattr(pc.matrix(m), "invert")


def test_3_6_C16_one_normaliser():
    """Review 3.6 C-16: materialize / write_out / cast_to / to_dense were four bodies of one
    conversion (now `convert(a, dt, Keep)` + `write_out`). The behaviours they had stay."""
    s = pc.symmetric(np.array([[1, 2], [2, 3]], dtype=np.int16)) * 2
    m = pc.materialize(s)  # keeps the structure, folds the factor
    assert isinstance(m, pc.SymmetricMatrix) and m.dtype == "int16" and m.scalar == 1
    np.testing.assert_array_equal(np.asarray(m), [[2, 4], [4, 6]])
    t = pc._native._cast(pc.matrix(np.array([[1, 2], [3, 4]], dtype=np.int8)).T, "float16")  # half: dense
    np.testing.assert_array_equal(np.asarray(t), np.array([[1, 3], [2, 4]], dtype=np.float16))
    with pytest.raises(ValueError, match="no cast to bool"):
        pc._native._cast(pc.matrix(np.ones((2, 2))), "bool")
    b = np.array([True, False, True])
    np.testing.assert_array_equal(np.asarray(pc.outer(b, b)), np.outer(b, b))  # bool rows stay bits


def test_3_4_C16_int_matmul_work_buffers_and_small_arnoldi():
    """Review 3.4 C-16: the int-via-dgemm product kept its work buffers on the heap (now storage)
    and eigvals_arnoldi's dense path read each element virtually; same values."""
    rng = np.random.default_rng(2)
    a = rng.integers(-5, 6, (70, 50), dtype=np.int16)
    b = rng.integers(-5, 6, (50, 60), dtype=np.int16)
    got = pc.matrix(a) @ pc.matrix(b)
    assert "int_panels" in pc._debug_last_kernel_trace()
    np.testing.assert_array_equal(np.asarray(got), a @ b)
    s = pc.symmetric(np.array([[2.0, 1.0], [1.0, 3.0]])) * 2  # n <= 2: the dense path, a view
    np.testing.assert_allclose(sorted(np.asarray(pc.eigvals_arnoldi(s, 2, 4)).real),
                               sorted(np.linalg.eigvalsh(2 * np.array([[2.0, 1.0], [1.0, 3.0]]))))


def test_6_0_blas_is_the_pinned_scipy_openblas64():
    """The engine computes with scipy-openblas64 (the prebuilt OpenBLAS NumPy and SciPy
    are built from), pinned in pyproject.toml: ILP64 (no 2^31 limits) and symbols renamed
    `scipy_<name>64_`, so it cannot clash with NumPy's own copy. It replaced a source build of
    OpenBLAS that failed where GitHub downloads are blocked."""
    from pathlib import Path

    info = pc._native._blas_info()
    assert "scipy_openblas64_" in Path(info["path"]).name
    assert "USE64BITINT" in info["config"]
    pyproject = (Path(__file__).resolve().parents[2] / "pyproject.toml").read_text()
    pinned = re.search(r'"scipy-openblas64==([0-9.]+)"', pyproject).group(1)
    assert info["config"].split()[1] == pinned, (info, pinned)  # e.g. "OpenBLAS 0.3.34.481.3  USE64BITINT ..."
    # Its results are NumPy's (same OpenBLAS version and kernels) on a product and a solve.
    rng = np.random.default_rng(0)
    a, b = rng.random((150, 150)) + 150 * np.eye(150), rng.random((150, 3))
    np.testing.assert_allclose(np.asarray(pc.matrix(a) @ pc.matrix(b)), a @ b, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(pc.solve(pc.matrix(a), pc.matrix(b))), np.linalg.solve(a, b), rtol=1e-12)


def test_3_4_C7_norm_and_dot_scale_each_value():
    """Review 3.4 C-7: the norm applied the view factor after summing squares (inf for
    norm(A * 1e-100), A = 1e200; NumPy 1e100); the dot did the same."""
    m = np.array([[1e200, 0.0]])
    assert pc.norm(pc.matrix(m) * 1e-100) == pytest.approx(np.linalg.norm(m * 1e-100))
    assert pc.norm(pc.vector([1e200, 0.0]) * 1e-100) == pytest.approx(1e100)
    assert pc.norm(pc.matrix(np.array([[1e-200]])) * 1e100) == pytest.approx(1e-100)
    v = pc.vector([1e200, 1.0]) * 1e-100
    assert pc.dot(v, v) == pytest.approx(1e200)


@pytest.mark.parametrize("op,msg", [
    (lambda a: pc.eigvals(a), "infs or NaNs"),
    (lambda a: pc.eig(a), "infs or NaNs"),
    (lambda a: pc.svd(a), "SVD did not converge"),
    (lambda a: pc.lstsq(a, pc.matrix(np.ones((2, 1)))), "Linear Least Squares"),
])
def test_3_4_C9_nan_input_raises_numpys_linalgerror_quietly(op, msg, capfd):
    """Review 3.4 C-9: NaN reached LAPACK's ?gebal / ?lascl, which printed to stderr and returned
    an "illegal argument" RuntimeError."""
    a = pc.matrix(np.array([[np.nan, 1.0], [1.0, 2.0]]))
    with pytest.raises(np.linalg.LinAlgError, match=msg):
        op(a)
    assert capfd.readouterr().err == ""


@pytest.mark.parametrize("shape", [(0, 3), (3, 0)])
def test_3_4_C10_empty_svd_full_matrices_are_identities(shape):
    a = np.zeros(shape)
    u, s, vh = pc.svd(pc.matrix(a), full_matrices=True)
    nu, ns, nvh = np.linalg.svd(a, full_matrices=True)
    np.testing.assert_array_equal(np.asarray(u), nu)
    np.testing.assert_array_equal(np.asarray(vh), nvh)
    assert np.asarray(s).shape == ns.shape


def test_3_4_C7_norm_of_scaled_views_of_every_path():
    """The per-element factor must reach every norm path (the typed one too: float16, identity)."""
    for m in (pc.matrix(np.ones((3, 3), np.float16)) * 3.0, pc.IdentityMatrix(3) * 3.0,
              pc.matrix(np.arange(6.0).reshape(2, 3)).T * -2.0, pc.matrix(np.ones((2, 2), np.int8)) * 3):
        assert pc.norm(m) == pytest.approx(np.linalg.norm(np.asarray(m).astype(np.float64)))


@pytest.mark.parametrize("shape", [(0, 3), (3, 0), (0, 0)])
def test_3_6_C12_norm_of_empty_matrices_as_numpy(shape):
    """Review 3.6 C-12: every norm order but fro raised for an empty matrix."""
    z = np.zeros(shape)
    for o in (None, "fro", "nuc", 1, -1, 2, -2, np.inf, -np.inf):
        try:
            want = float(np.linalg.norm(z, o))
        except ValueError:
            with pytest.raises(ValueError):
                pc.norm(pc.matrix(z), o)
            continue
        assert pc.norm(pc.matrix(z), o) == want


def test_3_7_C15_operator_details_as_numpy():
    """+B of a bool matrix is a bool matrix of its own, whichever NumPy is installed (NumPy returns it
    from 2.6 on and raised TypeError before)."""
    C = pc.spacetime.MinkowskiDiamond(2).sprinkle(6, seed=1).C
    for x in (pc.matrix(np.eye(2, dtype=bool)), pc.matrix(np.eye(3, 2, dtype=bool)).T, C, C.T):
        assert (type(+x), (+x).dtype) == (type(x), x.dtype)
        np.testing.assert_array_equal(np.asarray(+x), np.asarray(x))
    B = pc.matrix(np.eye(2, dtype=bool))
    P = +B
    B[0, 0] = False
    assert P[0, 0] and not B[0, 0]
    v = pc.vector([1.0, 2.0, 3.0])
    assert len(v) == len(v.T) == 3
    assert pc.MatrixBase.__array_priority__ == pc.VectorBase.__array_priority__ == 1e6  # set once (Python)
    np.testing.assert_array_equal(np.asarray(v.conjugate()), np.asarray(v.conj()))


def test_3_8_C10_public_functions_take_the_same_array_likes():
    """sum, norm, materialize and slogdet raised for an ndarray or a list (pybind's dump, or
    AttributeError), while trace / det / solve imported them."""
    a = np.array([[2.0, 1.0], [1.0, 3.0]])
    fns = {
        "trace": pc.trace, "det": pc.det, "slogdet": lambda x: pc.slogdet(x)[1], "inv": pc.inv,
        "sum": pc.sum, "norm": pc.norm, "norm2": lambda x: pc.norm(x, 2), "materialize": pc.materialize,
        "eigvalsh": pc.eigvalsh, "matrix_power": lambda x: pc.matrix_power(x, 2), "cholesky": pc.cholesky,
        "matmul": lambda x: pc.matmul(x, x), "divide": lambda x: pc.divide(x, x),
    }
    for name, f in fns.items():
        ref = np.asarray(f(pc.matrix(a)))
        for x in (a, a.tolist()):
            np.testing.assert_allclose(np.asarray(f(x)), ref, err_msg=name)
    assert pc.sum([1, 2, 3]) == 6 and pc.norm([3.0, 4.0]) == 5.0
    from pycauset import BlockMatrix

    assert pc.sum(BlockMatrix([[pc.matrix(a)]])) == a.sum()  # an engine matrix: read through the value reader


def test_3_6_C17_triangular_solve_is_one_trsm():
    """solve / solve_triangular of a triangular matrix ran a full LU (O(n^3))."""
    rng = np.random.default_rng(0)
    U = np.triu(rng.standard_normal((6, 6))) + 4 * np.eye(6)
    T = pc._native._pack_as(pc.matrix(U), "triangular", has_diagonal=True)
    b = rng.standard_normal((6, 3))
    for M, ref in ((T, U), (T.T, U.T), (T * 2, U * 2), (pc.diag([1.0, 2.0, 4.0]), np.diag([1.0, 2.0, 4.0]))):
        rhs = b[: ref.shape[0]]
        pc._debug_clear_kernel_trace()
        x = pc.solve_triangular(M, rhs)
        # (A diagonal matrix is answered from its diagonal: catalog 363; a thin right-hand side
        # by substitution over the stored rows: catalog 593.)
        want = "solve.diagonal" if ref.shape[0] == 3 else "cpu.solve.packed_triangular"
        assert pc._debug_last_kernel_trace() == want
        np.testing.assert_allclose(np.asarray(x), np.linalg.solve(ref, rhs))
    wide = rng.standard_normal((6, 65))  # past the thin limit: ?trsm on the dense form
    pc._debug_clear_kernel_trace()
    np.testing.assert_allclose(np.asarray(pc.solve_triangular(T, wide)), np.linalg.solve(U, wide))
    assert pc._debug_last_kernel_trace() == "cpu.solve.trsm"
    for S in (pc.TriangularMatrix(3), pc.diag([1.0, 0.0, 2.0])):  # strictly triangular / a zero pivot
        with pytest.raises(np.linalg.LinAlgError, match="Singular"):
            pc.solve(S, np.ones((3, 1)))


def test_complex_infinities_through_views_and_norms():
    """Found by the vector sweep. The norm of a complex vector with an infinite
    element was nan (BLAS zdotc mixed inf - inf into the sum; NumPy: inf). Through a view, the
    factor -1 is NumPy's negation (componentwise: -(inf + 0j) = -inf - 0j, it gave -inf + nan j)
    and every other factor NumPy's product (2 * (inf + inf j) = nan + nan j, it gave inf + inf j;
    (inf + 0j) * 2 = inf + nan j, F-113)."""
    z = np.array([complex(np.inf, 1), 1.0 + 0j, complex(np.inf, np.inf), complex(np.inf, 0)])
    v = pc.vector(z)
    assert pc.norm(v) == np.linalg.norm(z) == np.inf
    assert pc.norm(pc.vector(np.array([3 + 4j, 1j]))) == pytest.approx(np.linalg.norm([3 + 4j, 1j]), rel=1e-15)
    with np.errstate(invalid="ignore"):
        for got, want in ((-v, -z), (v * 1j, z * 1j), (v * (2 - 1j), z * (2 - 1j)), (2 * v, 2 * z), (v * 0.5, z * 0.5)):
            np.testing.assert_array_equal(to_np(got), want)
        m = pc.matrix(z.reshape(2, 2))
        np.testing.assert_array_equal(to_np(-m), -z.reshape(2, 2))
    assert complex(pc.sum(-v)) == complex(np.sum(-z))
    with np.errstate(invalid="ignore"):  # NumPy: 2 * (inf + inf j) is nan + nan j, so the norm is nan
        assert np.isnan(pc.norm(2 * v)) and np.isnan(np.linalg.norm(2 * z))
        assert pc.norm(-v) == np.linalg.norm(-z) == np.inf


def test_max_and_min_norms_propagate_nan():
    """The matrix 1 / -1 norms and the vector inf / -inf norms took std::max_element of the sums,
    which skips a nan unless it comes first: finite where NumPy's max gives nan."""
    a = np.array([[1.0, np.nan], [2.0, 3.0]])
    m = pc.matrix(a)
    for order, np_order in ((1, 1), (-1, -1), (np.inf, np.inf), (-np.inf, -np.inf)):
        assert np.isnan(pc.norm(m, order)) and np.isnan(np.linalg.norm(a, np_order)), order
    for p in (np.inf, -np.inf):
        assert np.isnan(pc.norm(pc.vector([1.0, np.nan, 2.0]), p))
    assert pc.norm(pc.matrix(np.array([[1.0, -4.0], [2.0, 3.0]])), 1) == 7.0


def test_svd_family_refuses_non_finite_input():
    """Maintainer decision: an SVD-based function of a matrix with an infinite or NaN
    element raises LinAlgError("SVD did not converge"), as NumPy 2.5 does on Windows. LAPACK's
    gesdd is undefined for such input: NumPy 2.5 on Linux returns nan values for an infinity (and
    LAPACK prints "illegal value"), so PyCauset decides the same way everywhere. A NaN raised
    before. cond with p = 1 / inf / 'fro' does not use the SVD (inf, as NumPy); lstsq with a
    non-finite b gives nan."""
    for bad in (np.inf, -np.inf, np.nan):
        m = pc.matrix(np.array([[1.0, bad], [2.0, 3.0]]))
        for f in (lambda: pc.svd(m), lambda: pc.matrix_rank(m), lambda: pc.pinv(m), lambda: pc.norm(m, 2),
                  lambda: pc.norm(m, "nuc"), lambda: pc.cond(m), lambda: pc.cond(m, -2)):
            with pytest.raises(np.linalg.LinAlgError, match="SVD did not converge"):
                f()
    m = pc.matrix(np.array([[1.0, np.inf], [2.0, 3.0]]))
    for p in (1, "fro"):
        assert pc.cond(m, p) == np.inf and np.linalg.cond(np.array([[1.0, np.inf], [2.0, 3.0]]), p) == np.inf
    for b in ([np.inf, 1.0], [np.nan, 1.0]):
        assert np.isnan(to_np(pc.lstsq(pc.matrix(np.eye(2)), pc.vector(b)))).all()


def test_eigh_non_convergence_is_linalg_error():
    """Special-value sweep: ?heevd not converging on a NaN or an infinity raised
    RuntimeError; NumPy raises LinAlgError("Eigenvalues did not converge")."""
    base = np.array([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]])
    for i, j, v in ((2, 0, np.nan), (1, 1, -np.inf)):
        a = base.copy()
        a[i, j] = v
        for np_f, pc_f in ((np.linalg.eigvalsh, lambda m: to_np(pc.eigvalsh(m))),
                           (lambda x: np.linalg.eigh(x)[0], lambda m: to_np(pc.eigh(m)[0]))):
            try:
                want = np_f(a)
            except np.linalg.LinAlgError:  # NumPy's outcome decides: LAPACK's for both
                with pytest.raises(np.linalg.LinAlgError, match="Eigenvalues did not converge"):
                    pc_f(pc.matrix(a))
            else:
                np.testing.assert_array_equal(pc_f(pc.matrix(a)), want)


@pytest.mark.parametrize("shape", [(0, 0), (0, 3), (3, 0), (1, 1), (1, 3), (3, 1), (2, 3)])
def test_square_only_functions_raise_as_numpy(shape):
    """Empty and non-square shapes (area 3.6 item 12 shape sweep): a non-square operand
    of det, slogdet, inv, solve, eig, eigvals, eigh, eigvalsh, cholesky and matrix_power raised
    ValueError, NumPy LinAlgError ("Last 2 dimensions of the array must be square"); cond of an
    empty matrix raised the norm's ValueError; eig of 0 x 0 raised RuntimeError (empty in NumPy)."""
    a = (np.arange(shape[0] * shape[1]).reshape(shape) % 3 + 1).astype(float)
    m = pc.matrix(a)
    pairs = {
        "det": (np.linalg.det, pc.det), "slogdet": (np.linalg.slogdet, pc.slogdet), "inv": (np.linalg.inv, pc.inv),
        "solve": (lambda x: np.linalg.solve(x, np.ones(x.shape[0])),
                  lambda x: pc.solve(x, pc.vector(np.ones(x.rows())))),
        "eig": (np.linalg.eig, pc.eig), "eigvals": (np.linalg.eigvals, pc.eigvals), "eigh": (np.linalg.eigh, pc.eigh),
        "eigvalsh": (np.linalg.eigvalsh, pc.eigvalsh), "cholesky": (np.linalg.cholesky, pc.cholesky),
        "matrix_power": (lambda x: np.linalg.matrix_power(x, 0), lambda x: pc.matrix_power(x, 0)),
        "cond": (np.linalg.cond, pc.cond),
    }
    for name, (np_f, pc_f) in pairs.items():
        try:
            np_f(a)
        except np.linalg.LinAlgError as e:
            with pytest.raises(np.linalg.LinAlgError, match=str(e)[:20]):
                pc_f(m)
        else:
            pc_f(m)


def test_identity_is_read_only_with_one_error_whatever_its_factor():
    # A plain identity raised the engine's RuntimeError, a scaled one TypeError.
    for I in (pc.identity(3), pc.identity(3) * 2, pc.identity(3, dtype="int8"), pc.identity(3).T):
        for key in ((0, 0), (0, 1), slice(None), (slice(0, 2), 1)):
            with pytest.raises(TypeError, match="read-only"):
                I[key] = 5


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_triangular_products_and_inverse_through_blas(dtype):
    # A product of float triangles ran a row loop (n = 2000: 121 ms, NumPy's dense
    # product 54) and a triangle's inverse was solve(A, I) (92 ms, ?trtri 28). Now ?trmm / ?trtri;
    # the values are NumPy's to rounding, the structures kept.
    n = 300
    rng = np.random.default_rng(2)
    u = np.triu(rng.random((n, n)) - 0.5).astype(dtype)
    u[np.diag_indices(n)] += 4  # well conditioned
    s = np.triu(rng.random((n, n)), 1).astype(dtype)  # strictly upper
    U = pc._native._pack_as(pc.matrix(u), "triangular", True)
    S = pc._native._pack_as(pc.matrix(s), "triangular", False)
    tol = 1e-4 if dtype == "float32" else 1e-11
    for X, Y, x, y in ((U, U, u, u), (U, S, u, s), (S, U, s, u), (S, S, s, s)):
        R = X @ Y
        assert type(R).__name__ == "TriangularMatrix"
        np.testing.assert_allclose(to_np(R), x.astype(np.float64) @ y.astype(np.float64), rtol=tol, atol=tol * n)
    C = pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=1).C
    c = to_np(C).astype(np.float64)
    np.testing.assert_allclose(to_np(C @ U), c @ u.astype(np.float64), rtol=tol, atol=tol * n)
    Ui = pc.inv(U)
    assert type(Ui).__name__ == "TriangularMatrix"
    np.testing.assert_allclose(to_np(Ui), np.linalg.inv(u.astype(np.float64)), rtol=tol * 10, atol=tol * 10)
    want = np.linalg.inv(2.0 * u.astype(np.float64))
    np.testing.assert_allclose(to_np(pc.inv(2.0 * U)), want, rtol=tol * 10, atol=tol * 10)
    u0 = u.copy()
    u0[5, 5] = 0
    with pytest.raises(np.linalg.LinAlgError):
        pc.inv(pc._native._pack_as(pc.matrix(u0), "triangular", True))


def test_compute_k_by_one_triangular_inverse():
    # K = C (aI + C)^-1 = I - a (aI + C)^-1, so K is -a times the inverse's strict upper
    # part (one ?trtri; the column back substitution took 143 ms at n = 2000).
    C = pc.spacetime.MinkowskiDiamond(2).sprinkle(400, seed=5).C
    c = to_np(C).astype(np.float64)
    for a in (2.0, -6.5, 0.3):
        want = c @ np.linalg.inv(a * np.eye(400) + c)
        K = pc.compute_k(C, a)
        assert type(K).__name__ == "TriangularMatrix" and K.dtype == "float64"
        np.testing.assert_allclose(to_np(K), np.triu(want, 1), rtol=1e-9, atol=1e-9 * np.abs(want).max())


@pytest.mark.filterwarnings("ignore::pycauset.PyCausetDTypeWarning")
@pytest.mark.filterwarnings("ignore::pycauset.PyCausetWarning")
def test_N1b_elementwise_operands_are_normalised_never_read_per_element():
    # PLAN N.1b step 1: the element-wise entry normalises its operands (bit views
    # packed, row-unreadable operands written out) and the kernels state their contracts; the
    # element-by-element fallbacks are gone. Every pairing here reads in bulk (a few single reads
    # at most: an identity's value, a rule's probe) and gives NumPy's values on the exported operands.
    import operator as o
    n = 40
    rng = np.random.default_rng(11)
    st = pc.spacetime.MinkowskiDiamond(2)
    C, D = st.sprinkle(n, seed=1).C, st.sprinkle(n, seed=2).C
    f = rng.random((n, n))
    sym = np.triu(f) + np.triu(f, 1).T
    anti = np.triu(f, 1) - np.triu(f, 1).T
    z = f + 1j * rng.random((n, n))
    herm = np.triu(z, 1) + np.triu(z, 1).conj().T + np.diag(np.diag(f))
    pack = pc._native._pack_as
    kinds = {
        "dense": pc.matrix(f), "dense.T": pc.matrix(f).T, "scaled": 2.5 * pc.matrix(f),
        "int": pc.matrix((f * 9).astype(np.int32)), "tri": pack(pc.matrix(np.triu(f)), "triangular", True),
        "tri.T": pack(pc.matrix(np.triu(f)), "triangular", True).T, "sym": pack(pc.matrix(sym), "symmetric", False),
        "anti.T": pack(pc.matrix(anti), "antisymmetric", False).T,
        "diag": pack(pc.matrix(np.diag(np.diag(f))), "diagonal", False),
        "identity": pc.identity(n), "causal": C, "causal.T": C.T, "C+C.T": C + C.T, "D-D.T": D - D.T,
        "0.5C": 0.5 * C, "bool sym": pc.materialize(C | C.T), "herm": pack(pc.matrix(herm), "hermitian", False),
        "complex": pc.matrix(z), "complex.conj": pc.matrix(z).conj(),
    }
    ref = {k: to_np(v) for k, v in kinds.items()}
    names = list(kinds)
    for i, x in enumerate(names):
        for y in names[i:i + 6]:
            for op in (o.add, o.sub, o.mul, o.truediv):
                with np.errstate(all="ignore"):
                    want = op(ref[x].astype(np.result_type(ref[x], np.int64) if ref[x].dtype == bool else ref[x].dtype),
                              ref[y].astype(np.result_type(ref[y], np.int64) if ref[y].dtype == bool else ref[y].dtype))
                pc._native._debug_access_count_start()
                try:
                    got = op(kinds[x], kinds[y])
                except (TypeError, ValueError):
                    pc._native._debug_access_count_stop()
                    continue  # a dtype rule (e.g. bool - bool raises as NumPy's)
                reads = pc._native._debug_access_count_stop()
                assert reads < n, f"{x} {op.__name__} {y}: {reads} per-element reads"  # O(1) reads only
                np.testing.assert_allclose(to_np(got), want, rtol=1e-6, atol=1e-6, equal_nan=True,
                                           err_msg=f"{x} {op.__name__} {y}")


@pytest.mark.filterwarnings("ignore::pycauset.PyCausetDTypeWarning")
def test_N1b_comparisons_normalise_mixed_dtypes_views_and_symmetric_pairs():
    # PLAN N.1b step 2: the comparison entry packs bit views, converts the narrower of
    # two dtypes when the other holds it exactly (NumPy compares in that common dtype), and two
    # symmetric matrices compare their stored upper rows (the lower triangle is the transpose).
    # Mixed dtypes were widened to 64-bit copies (int32 < float64 5.9 ms, NumPy 3.7; with a
    # transpose 16.9 ms); closures were read through the view.
    import operator as o
    rng = np.random.default_rng(3)
    n = 70
    dts = ["bool", "int8", "uint8", "int16", "int32", "int64", "uint64", "float16", "float32", "float64"]
    vals = {}
    for d in dts:
        if d == "bool":
            a = rng.random((n, n)) < 0.5
        elif d.startswith("u"):
            a = rng.integers(0, 60, (n, n)).astype(d)
        elif d.startswith("int"):
            a = rng.integers(-60, 60, (n, n)).astype(d)
        else:
            a = (rng.integers(-60, 60, (n, n)) + rng.choice([0, 0.5], (n, n))).astype(d)
        vals[d] = a
    ops = (o.eq, o.ne, o.lt, o.le, o.gt, o.ge)
    for d1 in dts:
        for d2 in dts:
            A, B = pc.matrix(vals[d1]), pc.matrix(vals[d2])
            for X, Y, x, y in ((A, B, vals[d1], vals[d2]), (A.T, B, vals[d1].T, vals[d2])):
                for op in ops:
                    np.testing.assert_array_equal(to_np(op(X, Y)), op(x, y), err_msg=f"{d1} {op.__name__} {d2}")
    st = pc.spacetime.MinkowskiDiamond(2)
    C, D = st.sprinkle(n, seed=1).C, st.sprinkle(n, seed=2).C
    c, d = to_np(C).astype(np.int64), to_np(D).astype(np.int64)
    s1 = np.triu(vals["float64"]) + np.triu(vals["float64"], 1).T
    s2 = np.triu(vals["int32"]).astype(np.float64)
    s2 = s2 + np.triu(s2, 1).T
    S1 = pc._native._pack_as(pc.matrix(s1), "symmetric", False)
    S2 = pc._native._pack_as(pc.matrix(s2), "symmetric", False)
    pairs = ((C + C.T, D + D.T, c + c.T, d + d.T), (0.5 * C, D, 0.5 * c, d), (S1, S2, s1, s2), (S1, S2.T, s1, s2),
             (C - C.T, D + D.T, c - c.T, d + d.T))
    for X, Y, x, y in pairs:
        for op in ops:
            np.testing.assert_array_equal(to_np(op(X, Y)), op(x, y))
    for m in (1, 2, 63, 64, 65, 130):  # two C + C.T closures: words of the bits, any size
        E = st.sprinkle(m, seed=1).C if m > 1 else pc.causal_matrix(np.zeros((1, 1), bool))
        F = pc.spacetime.MinkowskiDiamond(2).sprinkle(m, seed=2).C if m > 1 else E
        e, f2 = to_np(E).astype(np.int64), to_np(F).astype(np.int64)
        cases = ((E + E.T, F + F.T, e + e.T, f2 + f2.T),
                 (0.5 * (E + E.T), -1 * (F + F.T), 0.5 * (e + e.T), -(f2 + f2.T)))
        for X, Y, x, y in cases:
            for op in ops:
                np.testing.assert_array_equal(to_np(op(X, Y)), op(x, y), err_msg=f"{m} {op.__name__}")


@pytest.mark.parametrize("dt", ["int32", "float32", "float64", "complex64", "complex128"])
def test_frobenius_norm_of_packed_storage(dt):
    # The norm of a triangle, a symmetric-family matrix or a diagonal read all n^2
    # logical elements (0.14-0.6x NumPy for float / complex at n = 1024); now their stored
    # values, the symmetric family's off-diagonal ones twice (a diagonal: O(n)). Against NumPy,
    # with factor views.
    from tests.atlas import atlas as A

    old = A.N
    try:
        for n in (1, 7, 66):
            A.N = n
            for st in ("triangular", "strict_triangular", "symmetric", "antisymmetric", "hermitian", "skew_hermitian",
                       "diagonal"):
                try:
                    X = A.build(st, dt, A.reference(st, dt, 4), 4)
                except A.Unavailable:  # (the Hermitian kinds: complex dtypes only)
                    continue
                x = np.asarray(X).astype(np.complex128)
                tol = 1e-5 if dt in ("float32", "complex64") else 1e-12
                views = [(X, x), (X * 2.0, x * 2)] if dt != "int32" else [(X, x)]
                if dt.startswith("complex"):
                    views.append((X * (1 - 2j), x * (1 - 2j)))
                for V, v in views:
                    np.testing.assert_allclose(pc.norm(V), np.linalg.norm(v), rtol=tol, err_msg=f"{st} {n}")
    finally:
        A.N = old


def test_norm_of_bits_is_the_root_of_the_count():
    # The Frobenius norm of a bit matrix with factor 1 is sqrt(number of set bits),
    # from sum's popcount (POPCNT where the CPU has it): norm(C) at n = 4000 8.2 -> 0.12 ms.
    rng = np.random.default_rng(27)
    for n in (1, 63, 64, 65, 700):
        c = rng.random((n, n)) < 0.3
        for strict in (True, False):
            t = np.triu(c, 1 if strict else 0)
            C = pc._native._pack_as(pc.matrix(t, dtype="bool"), "triangular", not strict)
            for M, m in ((C, t), (C.T, t.T), (pc.matrix(c, dtype="bool"), c)):
                assert pc.norm(M) == np.sqrt(m.sum())
                assert pc.sum(M) == m.sum()
            assert np.isclose(pc.norm(C * 2.5), np.linalg.norm(t * 2.5))


def test_eigvals_of_triangular_and_diagonal_are_their_diagonal():
    # Eigenvalues of triangular (either orientation), diagonal and identity matrices
    # are their diagonal entries, exactly, in ?geev's result dtype (the dense solve took 1.3-16 ms
    # at n = 384). Any inf / nan element still raises, as NumPy.
    rng = np.random.default_rng(34)
    n = 40
    a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    for dt, rdt in (("float64", "complex128"), ("float32", "complex64"), ("complex64", "complex64"),
                    ("complex128", "complex128"), ("int16", "complex128"), ("bool", "complex128")):
        src = a if dt.startswith("complex") else (np.abs(a.real) > 1 if dt == "bool" else np.round(a.real * 5))
        T = pc.TriangularMatrix(n, dtype=dt, has_diagonal=True)
        pc._native._debug_fill(T, np.triu(src).astype(np.complex128))
        D = pc.DiagonalMatrix(n, dtype=dt)
        pc._native._debug_fill(D, np.diag(np.diag(src)).astype(np.complex128))
        views = [T, T.T, D, pc.IdentityMatrix(n, dtype=dt)] + ([T * 2.5] if dt != "bool" else [])
        for V in views:
            got = pc.eigvals(V)
            assert got.dtype == rdt, (dt, got.dtype)
            want = np.linalg.eigvals(np.asarray(V).astype(np.complex128))
            np.testing.assert_allclose(np.sort_complex(np.asarray(got).astype(np.complex128)), np.sort_complex(want),
                                       rtol=1e-5, atol=1e-5)
    T = pc.TriangularMatrix(3, dtype="float64", has_diagonal=True)
    pc._native._debug_fill(T, np.array([[1, np.inf, 0], [0, 2, 0], [0, 0, 3]], dtype=complex))
    with pytest.raises(np.linalg.LinAlgError):
        pc.eigvals(T)


def test_float_and_complex_closure_sums_and_norms_by_value_counts():
    # Maintainer decision: sums and Frobenius norms of closures C +- C^T (any cell
    # type, any factor) come from each logical value times how often it appears (C's popcount),
    # not from all n^2 elements; NumPy's summation order differs only in rounding.
    rng = np.random.default_rng(57)
    n = 90
    up = np.triu(rng.random((n, n)) < 0.3, 1)
    C = pc._native._pack_as(pc.matrix(up, dtype="bool"), "triangular", False)
    c = up.astype(np.float64)
    cases = [
        (0.5 * (C - C.T), 0.5 * (c - c.T)), ((C + C.T) / 3, (c + c.T) / 3), (C + C.T, c + c.T),
        (0.5j * (C - C.T), 0.5j * (c - c.T)), (((C - C.T) * 2.5).T, ((c - c.T) * 2.5).T),
        ((C + C.T) * -7, -7 * (c + c.T)),
    ]
    for X, x in cases:
        assert X.is_lazy or not pc._native._get_lazy()
        s = complex(pc.sum(X))
        assert abs(s - complex(x.sum())) <= 1e-12 * max(1.0, np.abs(x).sum())
        assert float(pc.norm(X)) == pytest.approx(float(np.linalg.norm(x)), rel=1e-13)
    # Empty counts contribute nothing: a closure with no set bits times inf is 0 off the
    # pattern's set cells (0 * inf would be nan).
    E = pc._native._pack_as(pc.matrix(np.zeros((5, 5), bool)), "triangular", False)
    assert float(pc.sum((E + E.T) / 3)) == 0.0


def test_norm_of_cast_views_over_causal_bits_by_counts():
    # The Frobenius norm of k * C and C + cI (cast views over causal bits) from C's
    # popcount (it read every element: 0.06x NumPy).
    rng = np.random.default_rng(59)
    for n in (1, 5, 130):
        up = np.triu(rng.random((n, n)) < 0.3, 1)
        C = pc._native._pack_as(pc.matrix(up, dtype="bool"), "triangular", False)
        c = up.astype(np.float64)
        for X, x in ((2.5 * C, 2.5 * c), (C * -3, -3 * c), (C - 0.5 * pc.identity(n), c - 0.5 * np.eye(n)),
                     ((C * 1.5).T, 1.5 * c.T)):
            assert float(pc.norm(X)) == pytest.approx(float(np.linalg.norm(x)), rel=1e-13, abs=1e-300)
            assert float(pc.sum(X)) == pytest.approx(float(x.sum()), rel=1e-13, abs=1e-12)


@pytest.mark.parametrize("cls,dtype", [(pc.SymmetricMatrix, "float64"), (pc.AntiSymmetricMatrix, "float64"),
                                       (pc.HermitianMatrix, "complex128"), (pc.SymmetricMatrix, "float32"),
                                       (pc.TriangularMatrix, "float64")])
def test_packed_matvec_is_deterministic(cls, dtype):
    # The packed kernel's parallel tasks claimed whichever scatter buffer was free, so each
    # buffer's sum depended on the schedule: repeated products of one stored symmetric matrix
    # differed in their last bits, and so did eigvals_arnoldi of it (lazy results off).
    n = 1500  # above the 4 MB of storage where the kernel goes parallel
    rng = np.random.default_rng(3)
    r = rng.standard_normal((n, n))
    if dtype == "complex128":
        r = r + 1j * rng.standard_normal((n, n))
    a = pc.TriangularMatrix(n, dtype=dtype, has_diagonal=True) if cls is pc.TriangularMatrix else cls(n, dtype=dtype)
    pc._native._debug_fill(a, r + (r.conj().T if cls is pc.HermitianMatrix else
                                   -r.T if cls is pc.AntiSymmetricMatrix else r.T))
    x = pc.vector(rng.standard_normal(n).astype(dtype))
    first = to_np(a @ x)
    for view in (a, a.T):
        ref = to_np(view @ x)
        for _ in range(10):
            np.testing.assert_array_equal(to_np(view @ x), ref)
    np.testing.assert_allclose(first, to_np(a) @ to_np(x), rtol=1e-5 if dtype == "float32" else 1e-12,
                               atol=1e-3 if dtype == "float32" else 1e-9)


@pytest.mark.parametrize("n", [1, 2, 3, 64, 65, 300])
def test_sum_and_norm_of_bool_symmetric_matrices_from_stored_bytes(n):
    # A bool symmetric matrix's sum is the count of its stored bytes (the diagonal's once, the rest
    # twice) and its norm the root of it; both read every element through the row reader / get()
    # (n = 1024: sum 0.68 ms, NumPy 0.35; norm 2.8 ms, NumPy 0.95).
    rng = np.random.default_rng(n)
    for density in (0.0, 0.3, 1.0):
        u = np.triu(rng.random((n, n)) < density)
        x = u | u.T
        m = pc.SymmetricMatrix(n, dtype="bool")
        pc._native._debug_fill(m, x.astype(np.complex128))
        for v in (m, m.T):
            assert pc.sum(v) == int(x.sum())
            assert pc.norm(v) == np.linalg.norm(x.astype(np.float64))


def test_closure_cells_written_eight_at_a_time():
    # One-byte closure cells are written eight at a time from each byte of C's bits (one multiply
    # spreads eight bits to eight lanes): & | ^ of two C + C.T closures, ~ of one and every
    # write-out of a closure. Wider cells keep the per-cell loop. Rows end inside a word, at a
    # word edge and past it; factors keep int8 cells, wrap nothing and widen.
    rng = np.random.default_rng(71)
    for n in (1, 2, 63, 64, 65, 66, 127, 128, 129, 200, 513):
        c = np.triu(rng.random((n, n)) < 0.4, 1)
        d = np.triu(rng.random((n, n)) < 0.5, 1)
        C, D = pc.causal_matrix(c), pc.causal_matrix(d)
        u, w = (c | c.T).astype(np.int64), (d | d.T).astype(np.int64)
        for k1, k2 in ((1, 1), (-3, 5), (40, -60), (300, 1)):
            X, Y = (C + C.T) * k1, (D + D.T) * k2
            x, y = np.asarray(X), np.asarray(Y)
            np.testing.assert_array_equal(x.astype(np.int64), u * k1, err_msg=f"{n} {k1}")
            np.testing.assert_array_equal(y.astype(np.int64), w * k2, err_msg=f"{n} {k2}")
            for got, want in ((X & Y, x & y), (X | Y, x | y), (X ^ Y, x ^ y), (~X, ~x)):
                assert got.dtype == pc.matrix(want).dtype, (n, k1, k2, got.dtype, want.dtype)
                np.testing.assert_array_equal(np.asarray(got), want, err_msg=f"{n} {k1} {k2}")
                assert type(got).__name__ == "SymmetricMatrix"
            if X.dtype == "int8" and Y.dtype == "int8" and pc._native._get_lazy():  # (lazy off: no closures)
                _ = X ^ Y
                assert pc._debug_last_kernel_trace() == "zip.xor"


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_recursive_lu_factors_as_getrf(dtype):
    # OpenBLAS's threaded ?getrf lost to its serial one on small matrices (`solve` at n = 384 on
    # a 10-core CPU: 4.4 ms, NumPy 1.4): the LU is the recursive ?getrf2 on ?trsm / ?gemm now
    # (LuFactor.hpp). Sizes around its panel and small-triangle thresholds, tall and wide
    # shapes, zero pivots, a singular matrix.
    rng = np.random.default_rng(17)
    real = np.dtype(dtype).kind == "f"
    tol = 2e-3 if np.dtype(dtype).itemsize in (4, 8) and dtype in (np.float32, np.complex64) else 1e-9

    def rand(m, n):
        a = rng.standard_normal((m, n))
        return (a if real else a + 1j * rng.standard_normal((m, n))).astype(dtype)

    for m, n in [(1, 1), (2, 2), (15, 15), (16, 16), (17, 17), (33, 33), (64, 64), (65, 65), (66, 130), (130, 66),
                 (129, 129), (200, 200), (5, 40), (40, 5), (17, 300), (300, 17)]:
        a = rand(m, n)
        p, l, u = (to_np(x) for x in pc.lu(pc.matrix(a)))
        k = min(m, n)
        assert l.shape == (m, k) and u.shape == (k, n)
        assert np.array_equal(np.triu(l, 1), np.zeros_like(l)) and np.array_equal(np.diag(l), np.ones(k, dtype=l.dtype))
        assert np.array_equal(np.tril(u, -1), np.zeros_like(u))
        # Partial pivoting: |l| <= 1, or sqrt(2) for complex (getrf's pivot measure is |re| + |im|).
        assert np.abs(l).max() <= (1.0 if real else np.sqrt(2.0)) + 1e-6
        assert p.dtype == np.int64 and np.array_equal(np.sort(p), np.arange(m))
        np.testing.assert_allclose((l @ u)[p], a, atol=tol * max(m, n))
        if m == n:
            b = rand(n, 3)
            A = pc.matrix(a)
            np.testing.assert_allclose(a @ to_np(pc.solve(A, pc.matrix(b))), b, atol=tol * n * 20)
            sign, logdet = np.linalg.slogdet(a.astype(np.complex128 if not real else np.float64))
            s2, l2 = pc.slogdet(A)
            np.testing.assert_allclose(float(l2), logdet, rtol=0, atol=tol * n)
            np.testing.assert_allclose(complex(s2), sign, atol=tol * n)
    # A zero first column (a zero pivot at the start) and a zero pivot inside a later block.
    for n, z in [(40, 0), (100, 70), (150, 149)]:
        a = rand(n, n)
        a[:, z] = 0
        with pytest.raises(np.linalg.LinAlgError):
            pc.solve(pc.matrix(a), pc.matrix(rand(n, 1)))
        assert complex(pc.det(pc.matrix(a))) == 0
        p, l, u = (to_np(x) for x in pc.lu(pc.matrix(a)))
        np.testing.assert_allclose((l @ u)[p], a, atol=tol * n)
    # The pivot is the first largest |a| (|re| + |im| for complex): the permutation of getrf.
    a = np.array([[1, 2, 3], [4, 5, 6], [4, 9, 1]]).astype(dtype)
    p = to_np(pc.lu(pc.matrix(a))[0])
    assert p[1] == 0  # row 1 of A is row 0 of L U (SciPy: P[:, 0] = [0, 1, 0])


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
def test_eigvals_of_diagonal_classes_check_only_their_diagonal(dtype):
    # eigvals of a float or complex diagonal or identity matrix read every row to look for an
    # inf or nan before taking the diagonal (0.64-1.3 ms at n = 384, NumPy 0.5-0.9; the integer
    # ones 3 us): such a matrix has no elements but its diagonal's, so only those are checked.
    # Values under every view; a non-finite diagonal entry or factor still raises, as NumPy.
    n = 41
    rng = np.random.default_rng(53)
    np_dt = to_np(pc.vector([0], dtype=dtype)).dtype
    vals = rng.standard_normal(n).astype(np_dt)
    if np_dt.kind == "c":
        vals = (vals + 1j * rng.standard_normal(n)).astype(np_dt)
    D = pc.DiagonalMatrix(n, dtype=dtype)
    for i in range(n):
        D[i, i] = vals[i].item()
    eye = pc.IdentityMatrix(n, dtype=dtype)
    views = [D, D.T, 2.5 * D, eye, 2.5 * eye, -eye] + ([D.conj(), (1 - 2j) * D, 2j * eye] if np_dt.kind == "c" else [])
    for q, X in enumerate(views):
        pc._native._debug_clear_kernel_trace()
        got = pc.eigvals(X)
        # (Empty: the derived-value cache answered from an earlier view's eigenvalues.)
        assert pc._debug_last_kernel_trace() in ("eigvals.diagonal", ""), q
        ref = np.diagonal(to_np(X))
        assert got.dtype == ("complex64" if np.finfo(dtype).bits == 32 else "complex128"), q
        np.testing.assert_array_equal(to_np(got).ravel(), ref.astype(to_np(got).dtype), err_msg=f"view {q}")
    for bad in (float("inf"), float("nan")):
        B = pc.DiagonalMatrix(n, dtype=dtype)
        for i in range(n):
            B[i, i] = vals[i].item()
        B[n // 2, n // 2] = bad
        with pytest.raises(np.linalg.LinAlgError):
            pc.eigvals(B)
    for X in (float("inf") * D, float("inf") * eye):
        with pytest.raises(np.linalg.LinAlgError):
            pc.eigvals(X)


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.int64])
def test_integer_storage_under_integer_factors_reads_by_span(dtype):
    # The typed reader applied an integer factor to integer storage one element at a time, the
    # factor's case tested for each (diagonal(A.T, 1) of an int8 antisymmetric matrix at
    # n = 1024: 5.6 us, the plain one 4.1): the case is decided once per span. Diagonals at
    # every offset and the whole matrix, for A.T (the factor -1 of an antisymmetric matrix), an
    # integer factor and a float one, against NumPy.
    n = 37
    rng = np.random.default_rng(59)
    base = rng.integers(-5, 6, (n, n)).astype(dtype)
    up, strict = np.triu(base), np.triu(base, 1)
    refs = [(pc.AntiSymmetricMatrix, {}, strict - strict.T), (pc.SymmetricMatrix, {}, up + strict.T),
            (pc.TriangularMatrix, {"has_diagonal": True}, up), (pc.TriangularMatrix, {"has_diagonal": False}, strict)]
    mats = [(pc.matrix(base), base)]
    for cls, kwargs, ref in refs:
        m = cls(n, dtype=dtype, **kwargs)
        for i, j in zip(*np.nonzero(np.triu(ref))):
            m[int(i), int(j)] = ref[i, j].item()
        mats.append((m, ref.astype(dtype)))
    for m, ref in mats:
        views = [(m, ref), (m.T, ref.T), (3 * m, 3 * ref.astype(np.int64)), (-7 * m.T, -7 * ref.T.astype(np.int64)),
                 (2.5 * m, 2.5 * ref)]
        for q, (X, x) in enumerate(views):
            name = f"{type(m).__name__} view {q}"
            np.testing.assert_array_equal(to_np(X), x, err_msg=name)
            for k in (0, 1, -1, 3, -(n - 1), n - 1):
                np.testing.assert_array_equal(to_np(pc.diagonal(X, k)), np.diagonal(x, k), err_msg=f"{name} offset {k}")
            assert pc.sum(X) == x.sum(), name


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
def test_lu_of_matrices_that_need_row_exchanges_at_every_block_size(dtype):
    # The LU hands row exchanges of 4096 elements or more to ?laswp and does smaller ones
    # itself; both must give ?getrf's factorization. A matrix with a zero diagonal exchanges
    # rows in every column (the suite's dominant matrices never do).
    npdt = dtype
    rng = np.random.default_rng(7)
    tol = 2e-3 if np.finfo(dtype).bits == 32 else 1e-9
    for shape in ((40, 40), (150, 150), (300, 300), (260, 140), (140, 260)):
        a = rng.standard_normal(shape)
        if npdt.startswith("complex"):
            a = a + 1j * rng.standard_normal(shape)
        a = a.astype(npdt)
        np.fill_diagonal(a, 0)
        m = pc.matrix(a)
        p, lo, up = pc.lu(m)
        np.testing.assert_allclose((to_np(lo) @ to_np(up))[to_np(p)], a, atol=tol * 10, err_msg=str(shape))
        # Partial pivoting by ?getrf's measure, |re| + |im|: no multiplier's modulus above sqrt(2).
        assert np.abs(to_np(lo)).max() <= (2 ** 0.5 if npdt.startswith("complex") else 1) + 1e-6
        if shape[0] == shape[1]:
            b = rng.standard_normal((shape[0], 3)).astype(npdt)
            want = np.linalg.solve(a.astype("complex128" if npdt.startswith("complex") else "float64"), b)
            np.testing.assert_allclose(to_np(pc.solve(m, pc.matrix(b))), want, rtol=tol * 50, atol=tol * 50)
            sign, logdet = pc.slogdet(m)
            wsign, wlogdet = np.linalg.slogdet(a.astype("complex128" if npdt.startswith("complex") else "float64"))
            np.testing.assert_allclose(logdet, wlogdet, rtol=tol)
            np.testing.assert_allclose(sign, wsign, atol=tol * 50)


def test_det_beyond_double_range_is_not_nan():
    # The determinant was the running product of the LU pivots: a product that left double
    # range on the way gave nan (inf * 1e-200 * ...; any complex product with an infinite
    # part), where the determinant is finite or +-inf. NumPy: sign * exp(log|det|).
    a = np.diag([1e200, 1e200, 1e-200, 1e-200, 3.0])
    assert pc.det(pc.matrix(a)) == pytest.approx(3.0, rel=1e-12)
    assert pc.det(pc.matrix(a.astype(complex) * 1j)) == pytest.approx(3.0j, rel=1e-12)
    big = np.random.default_rng(0).standard_normal((400, 400))
    with np.errstate(all="ignore"):
        want = np.linalg.det(big)
    assert np.isinf(want) and pc.det(pc.matrix(big)) == want
    tiny = big * 1e-3
    assert pc.det(pc.matrix(tiny)) == 0.0 == np.linalg.det(tiny)
    c = big + 1j * np.random.default_rng(1).standard_normal((400, 400))
    got = complex(pc.det(pc.matrix(c)))
    assert not np.isnan(got.real) and not np.isnan(got.imag) and np.isinf(abs(got))
    assert pc.det(pc.matrix(np.zeros((3, 3)))) == 0.0
    assert np.isnan(pc.det(pc.matrix(np.array([[np.nan, 1.0], [2.0, 3.0]]))))


@pytest.mark.parametrize("route", ["dense", "diagonal", "triangular", "complex"])
def test_det_through_subnormal_partial_products_keeps_its_digits(route):
    # The running product passed through 1e-320 (a subnormal, 5 digits) and ended finite, so it
    # was kept: det(diag(1e-200, 1e-120, 1e200, 1e120)) gave 0.99998887. Now a scaled product.
    d = np.array([1e-200, 1e-120, 1e200, 1e120])
    if route == "dense":
        m = pc.matrix(np.diag(d) + np.diag([1e-300, 1e-300, 1e-300], 1))
    elif route == "diagonal":
        m = pc.diag(d)
    elif route == "triangular":
        m = pc.TriangularMatrix(4, dtype="float64", has_diagonal=True)
        pc._native._debug_fill(m, np.diag(d))
    else:
        m = pc.matrix(np.diag(d.astype(complex) * np.array([1j, 1, 1, -1j])))
    assert complex(pc.det(m)) == pytest.approx(1.0, rel=1e-14)


@pytest.mark.parametrize("dtype", ["float32", "complex64"])
@pytest.mark.parametrize("n", [31, 32, 64, 1000, 20000])
def test_single_precision_norm_is_computed_in_double(dtype, n):
    # The norm of float32 / complex64 storage summed its squares with BLAS dsdot, whose
    # OpenBLAS kernel multiplies 32 values at a time in single precision: from 32 elements
    # the norm of (3e19, 4e19, 0, ...) was inf, and of n values of 1e-25 zero or a fraction
    # of the right one.
    big = np.zeros(n, dtype)
    big[0], big[1] = 3e19, 4e19
    assert pc.norm(pc.vector(big)) == pytest.approx(5e19, rel=1e-6)
    tiny = np.full(n, 1e-25, dtype)
    want = np.linalg.norm(tiny.astype(np.complex128))
    assert pc.norm(pc.vector(tiny)) == pytest.approx(want, rel=1e-6)
    assert pc.norm(pc.matrix(tiny.reshape(1, n))) == pytest.approx(want, rel=1e-6)


def test_a_scaled_causal_matrix_reads_its_empty_triangle_as_zero_under_an_infinite_factor():
    # A lazily scaled causal matrix (0.5 * C, a view over C's bits) times inf or nan read nan at
    # M[i, j] of its empty triangle and diagonal (the stored 0 times the factor) where export
    # gives 0, the structural zero of every triangle (+0.0: ViewValue.hpp's rule).
    n = 6
    C = pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=3).C
    c = to_np(C).astype(np.float64)
    strict = np.triu(np.ones((n, n), dtype=bool), 1)
    for M, m, stored in ((0.5 * C, 0.5 * c, strict), ((0.5 * C).T, (0.5 * c).T, strict.T)):
        for f in (np.inf, -np.inf, np.nan):
            with np.errstate(invalid="ignore"):
                want = np.where(stored, m * f, 0.0)
            X = M * f
            for got in (to_np(X), np.array([[X[i, j] for j in range(n)] for i in range(n)])):
                np.testing.assert_array_equal(got, want)
                np.testing.assert_array_equal(np.signbit(got), np.signbit(want))


def test_matrix_power_exact_when_only_an_intermediate_power_passes_64_bits():
    # matrix_power squared through matmul, whose exact integer products raised OverflowError when
    # an intermediate power passed 64 bits although the result fits: C^32 of a 70-element chain
    # holds binom(68, 31) ~ 2.8e19 at its corner, while C^68 is at most 68 and C^70 is zero.
    import math

    from pycauset import synthetic

    n = 70

    def chain_power(k):  # exact: the chains of k steps from i to j in a total order
        return np.array([[math.comb(j - i - 1, k - 1) if j - i >= k else 0 for j in range(n)]
                         for i in range(n)], dtype=object)

    C = synthetic.chain(n).C
    for k in (42, 48, 60, 68, 69, 70, 100):
        P = pc.matrix_power(C, k)
        assert isinstance(P, pc.TriangularMatrix)
        np.testing.assert_array_equal(to_np(P).astype(object), chain_power(k))
    P = pc.matrix_power(C, 29)  # binom(68, 28) ~ 1.0e19 passes int64: uint64
    assert P.dtype == "uint64"
    np.testing.assert_array_equal(to_np(P).astype(object), chain_power(29))
    with pytest.raises(OverflowError):
        pc.matrix_power(C, 32)  # binom(68, 31) ~ 2.8e19 passes uint64
    U = pc.matrix(np.triu(np.ones((n, n), np.uint8), 1))  # unsigned: uint64 holds up to 2^64 - 1
    P = pc.matrix_power(U, 40)  # binom(68, 39) ~ 1.4e19
    assert P.dtype == "uint64"
    np.testing.assert_array_equal(to_np(P).astype(object), chain_power(40))
    # A dense non-negative matrix that is not nilpotent, past the bound: exact against object ints.
    rng = np.random.default_rng(0)
    A = np.triu(rng.integers(0, 3, size=(12, 12)), 1) + np.eye(12, dtype=np.int64)
    exact = np.linalg.matrix_power(A.astype(object), 20)
    np.testing.assert_array_equal(to_np(pc.matrix_power(pc.matrix(A), 20)).astype(object), exact)


def test_infinity_norm_of_an_empty_vector():
    # NumPy 2.4: the inf norm of an empty vector is 0.0 (it raised "norm: empty vector"); -inf
    # raises, NumPy's minimum of nothing.
    e = pc.vector(np.zeros(0))
    assert pc.norm(e, np.inf) == np.linalg.norm(np.zeros(0), np.inf) == 0.0
    with pytest.raises(ValueError):
        pc.norm(e, -np.inf)


def test_eigvals_arnoldi_zero_triangular_and_argument_checks():
    # The zero matrix (n >= 3, dense or the closure 0.5 * (C - C.T) of an antichain) raised
    # "TridiagEigen: eigen decomposition failed": the Krylov start A v0 / ||A v0|| was 0 / 0. The
    # causal matrix (strictly triangular, every eigenvalue 0) gave "converged" values of modulus
    # 0.09-6.4, eigenvalues of matrices within about 1e-15 ||C|| of it; a triangular matrix's
    # eigenvalues are its diagonal (an inf or nan off it still raises, as NumPy). k = 2.5 and "2"
    # were truncated / parsed, and tol <= 0 or nan ran every restart to "did not converge".
    import pycauset.synthetic as synthetic

    for n in (3, 30):
        w = to_np(pc.eigvals_arnoldi(pc.zeros((n, n)), 2))
        assert w.shape == (2,) and np.all(w == 0)
    for n in (3, 50):
        c = synthetic.antichain(n).C
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            d = 0.5 * (c - c.T)
        w = to_np(pc.eigvals_arnoldi(d, 1))
        assert w.shape == (1,) and np.all(w == 0)
    c = pc.spacetime.MinkowskiDiamond(2).sprinkle(500, seed=2).C
    for a in (c, c.T):
        w = to_np(pc.eigvals_arnoldi(a, 2))
        assert w.shape == (2,) and np.all(w == 0)
    t, ref = _tri(40, "float64", True, 3)
    d = np.diag(ref)
    got = to_np(pc.eigvals_arnoldi(t, 5))
    np.testing.assert_array_equal(got, d[np.argsort(-np.abs(d), kind="stable")][:5].astype(complex))
    t[0, 5] = float("nan")
    with pytest.raises(RuntimeError):
        pc.eigvals_arnoldi(t, 2)
    s = pc.matrix(np.add.outer(np.arange(20.0), np.arange(20.0)))
    for k in (2.5, "2"):
        with pytest.raises(TypeError):
            pc.eigvals_arnoldi(s, k)
    with pytest.raises(TypeError):
        pc.eigvals_arnoldi(s, 2, 10.5)
    for tol in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="tol"):
            pc.eigvals_arnoldi(s, 2, tol=tol)


def test_matrix_power_takes_an_integer_exponent():
    # matrix_power(A, 0.5) raised "unsupported operand type(s) for &" from the squaring loop.
    A = pc.matrix([[1.0, 2.0], [3.0, 4.0]])
    for bad in (0.5, 2.0, "2"):
        with pytest.raises(TypeError, match="exponent must be an integer"):
            pc.matrix_power(A, bad)
    np.testing.assert_allclose(to_np(pc.matrix_power(A, np.int64(2))), np.linalg.matrix_power(to_np(A), 2))


def test_pinv_cutoff_is_numpys_rtol_none_not_its_default():
    # pinv's page said "NumPy's default cutoff"; PyCauset's cutoff is max(m, n) * eps * max(s),
    # NumPy's pinv(a, rtol=None). NumPy 2.4's default (rcond=1e-15) keeps the round-off singular
    # values of this rank-2 float32 matrix and gives entries near 6e8.
    rng = np.random.default_rng(0)
    u = rng.standard_normal((6, 2)).astype(np.float32)
    a = (u @ u.T).astype(np.float32)
    p = to_np(pc.pinv(pc.matrix(a)))
    np.testing.assert_allclose(p, np.linalg.pinv(a, rtol=None), rtol=1e-2, atol=1e-3)
    assert np.abs(p).max() < 1.0


def test_qr_signs_real_as_numpy_complex_up_to_a_row_sign():
    # qr's page said "with NumPy's signs": true for real input; for complex input a row of R
    # (with Q's matching column) can be -1 times NumPy's (the last row of some 2 x 2 Hermitian
    # matrices); Q R = a always.
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(2, 5))
        x = rng.standard_normal((n, n))
        for m in (x, x @ x.T):
            q, r = (to_np(t) for t in pc.qr(pc.matrix(m)))
            qn, rn = np.linalg.qr(m)
            np.testing.assert_allclose(r, rn, atol=1e-10)
            np.testing.assert_allclose(q, qn, atol=1e-10)
        z = x + 1j * rng.standard_normal((n, n))
        for m in (z, z @ z.conj().T):
            q, r = (to_np(t) for t in pc.qr(pc.matrix(m)))
            rn = np.linalg.qr(m)[1]
            s = np.diagonal(r) / np.diagonal(rn)
            np.testing.assert_allclose(np.abs(s), 1, atol=1e-10)
            np.testing.assert_allclose(s.imag, 0, atol=1e-10)
            np.testing.assert_allclose(s[:, None] * rn, r, atol=1e-9 * np.abs(rn).max())
            np.testing.assert_allclose(q @ r, m, atol=1e-9 * np.abs(m).max())


def test_eigvals_of_single_precision_input_is_solved_in_single_precision():
    # Accepted 2026-12-05: float32 input is solved in single precision (sgeev; NumPy solves in
    # double and rounds). The eig / eigvals pages now say so and name the cast for more digits.
    rng = np.random.default_rng(0)
    a = rng.standard_normal((120, 120)).astype(np.float32)
    ref = np.sort_complex(np.linalg.eigvals(a.astype(np.float64)))
    w32 = pc.eigvals(pc.matrix(a))
    w64 = pc.eigvals(pc.matrix(a).astype("float64"))
    assert w32.dtype == "complex64" and w64.dtype == "complex128"
    err32 = np.abs(np.sort_complex(to_np(w32).astype(complex)) - ref).max() / np.abs(ref).max()
    err64 = np.abs(np.sort_complex(to_np(w64)) - ref).max() / np.abs(ref).max()
    assert 1e-9 < err32 < 1e-4 and err64 < 1e-12


def test_none_as_a_matrix_or_vector_operand_raises_instead_of_crashing():
    # pybind11 passed None to the engine as a null pointer (a segfault).
    v = pc.vector([1.0, 2.0])
    for f in (lambda: v @ None, lambda: v.T @ None, lambda: pc.vector([1, 2]) @ None,
              lambda: pc.dot(v, None), lambda: v.dot(object())):
        with pytest.raises(TypeError):
            f()
    with pytest.raises(TypeError, match="dot: other must be"):
        v.dot(None)
    assert v.dot(np.array([1.0, 1.0])) == 3.0
    with pytest.raises((TypeError, ValueError)):
        pc.eigvals_arnoldi(None, 1)
    with pytest.raises((TypeError, ValueError)):
        pc.materialize(None)


def test_none_in_a_vector_bitwise_operation_is_not_the_inversion():
    # None marked ~v inside the binding: v | None, v ^ None and None & v of an integer
    # vector returned ~v.
    v = pc.vector(np.array([1, 2, 3], dtype=np.int32))
    for f in (lambda: v & None, lambda: None & v, lambda: v | None, lambda: None | v,
              lambda: v ^ None, lambda: None ^ v):
        with pytest.raises(TypeError, match="unsupported operand"):
            f()
    assert np.array_equal(np.asarray(~v), [-2, -3, -4])


@pytest.mark.parametrize("dt", ["complex128", "complex64"])
@pytest.mark.parametrize("skew", [False, True])
def test_a_hermitian_diagonal_stays_real_under_a_real_factor(dt, skew):
    # 24b (maintainer decision): a Hermitian diagonal is real (skew-Hermitian: imaginary); its
    # other part is a structural zero under any real factor, inf and nan included. The complex
    # product gave NumPy's inf + nan i for (inf + 0i) * 2.
    n = 5
    H = (pc.SkewHermitianMatrix if skew else pc.HermitianMatrix)(n, dt)
    H[0, 1] = 1 + 2j
    H[0, 0] = complex(0, np.inf) if skew else np.inf
    H[2, 2] = complex(0, np.nan) if skew else np.nan
    H[3, 3] = 3j if skew else 3.0
    other = (lambda z: np.real(z)) if skew else (lambda z: np.imag(z))
    for s in (2.0, -1.0, 0.5, np.inf, np.nan):
        V = H * s
        for got in (np.diagonal(np.asarray(V)), np.array([V[i, i] for i in range(n)]),
                    np.diagonal(np.asarray(V.T)), np.diagonal(np.asarray(V.conj())),
                    np.diagonal(np.asarray(V.copy())), np.asarray(pc.diagonal(V)),
                    np.diagonal(np.array([np.asarray(V[i]) for i in range(n)])),
                    np.diagonal(np.asarray(V + pc.matrix(np.zeros((n, n), dtype=dt))))):
            assert np.array_equal(other(got), np.zeros(n)), (s, got)
        if np.isfinite(s):  # (under inf the off-diagonal pair is inf * 2i + inf * -2i: nan, as NumPy)
            assert not np.isnan(other(pc.sum(V)))
        assert not np.isnan(other(pc.trace(V)))


def test_an_exactly_singular_matrix_is_factored_as_numpy_factors_it():
    # The LU ran on the row-major buffer, so it factored A^T; for this matrix that
    # LU's last pivot rounds to 1e-16 and inv returned a ~5.6e15 matrix where NumPy raises.
    a = np.array([[4.0, -1.0, -10.0], [-4.0, 2.0, 8.0], [-2.0, 3.0, 0.0]])
    m = pc.matrix(a)
    with pytest.raises(np.linalg.LinAlgError):
        pc.inv(m)
    with pytest.raises(np.linalg.LinAlgError):
        pc.solve(m, pc.vector([1.0, 1.0, 1.0]))
    assert pc.det(m) == np.linalg.det(a) == 0.0
    rng = np.random.default_rng(70)
    for dt in (np.float32, np.float64, np.complex64, np.complex128):
        for n in (1, 2, 5, 33, 130):
            b = rng.standard_normal((n, n)) + n * np.eye(n)
            b = b.astype(dt) if np.dtype(dt).kind == "f" else (b + 1j * rng.standard_normal((n, n))).astype(dt)
            rhs = rng.standard_normal((n, 3)).astype(dt)
            tol = 1e-4 if dt in (np.float32, np.complex64) else 1e-10
            x = np.asarray(pc.solve(pc.matrix(b), pc.matrix(rhs)))
            np.testing.assert_allclose(x, np.linalg.solve(b, rhs), rtol=tol, atol=tol)
            np.testing.assert_allclose(np.asarray(pc.inv(pc.matrix(b))), np.linalg.inv(b), rtol=tol, atol=tol)
            if n <= 5:  # det grows like n^n: n = 33 is past float32
                np.testing.assert_allclose(pc.det(pc.matrix(b)), np.linalg.det(b), rtol=tol)


def test_a_single_precision_determinant_is_in_float32_range():
    # Det of a float32 matrix past float32's range was finite (1e60); NumPy's is inf.
    for dt in ("float32", "complex64"):
        m = pc.matrix(np.eye(3) * 1e20, dtype=dt)
        assert np.isinf(abs(pc.det(m)))
        assert pc.det(pc.matrix(np.eye(3) * 1e-20, dtype=dt)) == 0.0
        small = pc.matrix(np.eye(3) * 1e10, dtype=dt)
        assert abs(pc.det(small)) == pytest.approx(1e30, rel=1e-6)
        assert np.isinf(abs(pc.det(small * 1e5)))  # derived from the cached det(small): 1e45
    assert pc.det(pc.matrix(np.eye(3) * 1e20)) == pytest.approx(1e60)  # float64 keeps its range


def test_an_integer_factor_past_two_to_the_53_is_exact_or_materialised():
    # 2**53 + 1 converted to the double 2**53 passed the bound, so A * (2**53 + 1) was
    # A * 2**53 (a lazy view with a double factor).
    k = 2**53 + 1
    A = pc.matrix(np.array([[1, 3]], np.int64))
    assert np.asarray(A * k).tolist() == [[k, 3 * k]]
    assert np.asarray(pc.vector([True, False]) * k).tolist() == [k, 0]
    C = pc.causal_matrix(np.array([[0, 1], [0, 0]], bool))
    assert int((k * C)[0, 1]) == k
    assert np.asarray(A * -k).tolist() == [[-k, -3 * k]]
    assert np.asarray(A * 2**53).tolist() == [[2**53, 3 * 2**53]]


def test_cond_matrix_rank_and_norm_edges_of_tester_e():
    # Cond of a non-square matrix returned inf for the orders that need the inverse.
    a = np.array([[1.0, 1.0, 2.0], [3.0, 5.0, 5.0]])
    for p in (1, -1, np.inf, -np.inf, "fro", "nuc"):
        for M in (pc.matrix(a), pc.matrix(a).T):
            with pytest.raises(np.linalg.LinAlgError, match="square"):
                pc.cond(M, p)
    assert pc.cond(pc.matrix(a)) == pytest.approx(np.linalg.cond(a))
    # A negative tol counts every singular value; 1-D inputs are vectors.
    assert pc.matrix_rank(pc.matrix(np.diag([1.0, 0.0])), tol=-1.0) == 2
    assert pc.matrix_rank(pc.vector([1.0, 2.0])) == 1
    assert pc.matrix_rank([0.0, 0.0]) == 0
    assert pc.norm([3.0, 4.0], 1) == 7.0
    assert pc.norm([[3.0, 4.0]], 1) == 4.0


def test_a_half_precision_structured_matrix_keeps_its_class_under_a_complex_factor():
    # A complex scalar times a float16 triangular / diagonal / symmetric / identity
    # matrix was a DenseMatrix (eigvals then took ?geev's order); every other dtype keeps the class.
    dt = "float16"
    T = pc.TriangularMatrix(3, dtype=dt, has_diagonal=True)
    T[:, :] = np.triu([[1, 2, 3], [0, 5, 6], [0, 0, 9]])
    S = pc.SymmetricMatrix(2, dtype=dt)
    S[:, :] = [[1, 2], [2, 3]]
    D = pc.diag(pc.vector([1.0, 2.0], dtype=dt))
    I = pc.identity(2, dtype=dt)
    for X, cls in ((T, "TriangularMatrix"), (D, "DiagonalMatrix"), (S, "SymmetricMatrix"),
                   (I, "DiagonalMatrix")):
        for s in (1j, 2.5 + 1j):
            R = s * X
            # float16 with a Python complex is complex64 as in NumPy (catalog 305).
            assert type(R).__name__ == cls and str(R.dtype) == "complex64"
            want = np.asarray(X).astype(np.complex128) * s
            np.testing.assert_array_equal(np.asarray(R).astype(np.complex128),
                                          want.astype(np.complex64).astype(np.complex128))
    np.testing.assert_array_equal(np.asarray(pc.eigvals(1j * T.T)).astype(complex), [1j, 5j, 9j])


def test_a_product_of_scaled_views_whose_factors_compose_out_of_range_uses_their_values():
    # S t (A @ B) with s t = 1e400 (inf) or 1e-400 (0) gave inf / nan / 0 where the
    # values (s A) @ (t B) are in range.
    A = pc.matrix(np.eye(2) * 1e-150)
    B = pc.matrix(np.eye(2) * 1e150)
    np.testing.assert_allclose(np.asarray((1e200 * A) @ (1e200 * A)), np.eye(2) * 1e100)
    np.testing.assert_allclose(np.asarray((1e-200 * B) @ (1e-200 * B)), np.eye(2) * 1e-100)
    np.testing.assert_allclose(np.asarray((1e-200 * B) @ (1e-200 * pc.vector([1e150, 1e150]))), [1e-100, 1e-100])
    np.testing.assert_allclose(np.asarray((1e-200 * pc.vector([1e150, 1e150])) @ (1e-200 * B)), [1e-100, 1e-100])
    Z = pc.matrix(np.array([[1.0, 0.0], [0.0, 0.0]]))
    E = pc.matrix(np.array([[0.0, 0.0], [0.0, 1.0]]))
    np.testing.assert_array_equal(np.asarray((1e200 * Z) @ (1e200 * E)), np.zeros((2, 2)))
    assert pc.sum((1e-200 * B) @ (1e-200 * B)) == pytest.approx(2e-100)


@pytest.mark.parametrize("view", [lambda a: a.T, lambda a: a.H])
def test_eigvals_after_the_transpose_is_a_fresh_answer(view):
    """Once eigvals(A.T) was cached, eigvals(A) of a general matrix came back in A.T's
    order (LAPACK orders a matrix and its transpose differently); the other way round too."""
    a = np.random.default_rng(0).standard_normal((4, 4))
    A = pc.matrix(a)
    pc.eigvals(view(A))
    np.testing.assert_array_equal(np.asarray(pc.eigvals(A)), np.asarray(pc.eigvals(pc.matrix(a))))
    B = pc.matrix(a)
    pc.eigvals(B)
    np.testing.assert_array_equal(np.asarray(pc.eigvals(B.T)), np.asarray(pc.eigvals(pc.matrix(a.T.copy()))))


def test_a_complex_factor_with_one_infinite_part_multiplies_as_numpy():
    # 1 * (inf + 1j) composed by std::complex was inf + nan j: every element nan + nan j.
    a = np.array([[2 + 0j, 1 + 1j, 0j, 3j]])
    for s in (complex(np.inf, 1), complex(0, np.inf), complex(-np.inf, 2), complex(1, -np.inf)):
        with np.errstate(all="ignore"):
            np.testing.assert_array_equal(np.asarray(pc.matrix(a) * s), a * s)
            np.testing.assert_array_equal(np.asarray(s * pc.vector(a[0])), s * a[0])
            np.testing.assert_array_equal(np.asarray(pc.matrix(a.astype(np.complex64)) * np.complex64(s)),
                                          a.astype(np.complex64) * np.complex64(s))


def test_pickling_an_identity_keeps_its_factor_not_its_rounded_value():
    # (1e40 * I) of complex64 holds inf + 0j; the pickle multiplied that value in as
    # the factor again, and inf + 0j times the unit 1 + 0j came back inf + nan j.
    import copy
    import pickle

    cases = (1e40 * pc.identity(2, dtype="complex64"),
             (pc.identity(3, dtype="complex64") * (1 + 2j)).conj(),
             pc.identity([2, 3]) * 2.5, pc.identity(2, dtype="float16") * 1e10,
             pc.identity(2, dtype="complex128") * float("inf"))
    for X in cases:
        for Y in (pickle.loads(pickle.dumps(X)), copy.deepcopy(X)):
            assert type(Y) is type(X) and Y.dtype == X.dtype
            np.testing.assert_array_equal(np.asarray(Y), np.asarray(X))


def test_norms_of_rounding_and_infinite_views_read_the_values_the_view_exports():
    # Norms of a lazily scaled half / single vector used the unrounded products, and
    # an inf factor gave nan (|f| * structural 0, and a real inf times a complex 0 part).
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        views = [pc.vector([2.0, 3.0], dtype="float16") * 65504.0, 1e-10 * pc.vector([3.0], dtype="float16"),
                 pc.vector([1 + 2j, 3 - 1j], dtype="complex64") * 2.7,
                 pc.vector([-np.inf, 1.0, -2.0], dtype="float16") * np.inf,
                 pc.AntiSymmetricMatrix(1, dtype="float64") * np.inf]
        views += [pc.identity(2, dtype=dt) * np.inf for dt in ("float16", "float32", "float64", "complex128")]
        for V in views:
            e = np.asarray(V)
            want = np.linalg.norm(e.astype(np.complex128 if np.iscomplexobj(e) else np.float64))
            got = pc.norm(V)
            assert got == pytest.approx(want, rel=1e-6, nan_ok=True), (V, got, want)
            if isinstance(V, pc.VectorBase):
                for p in (1, np.inf):
                    assert pc.norm(V, p) == pytest.approx(np.linalg.norm(e.astype(complex), p), rel=1e-6, nan_ok=True)


def test_a_folded_factor_that_would_overflow_writes_the_view_out_first():
    # 1e300 * M then * 1e10 folded into the factor inf (0 read nan, 1e-300 inf).
    M = pc.matrix(np.array([[0.0, 1e-300, -2e-300]]))
    V = 1e300 * M
    with np.errstate(all="ignore"):
        for r, k in ((V * 1e10, 1e10), (V * 2.0**64, 2.0**64), (V / 2.0**-40, 2.0**40)):
            assert np.asarray(r).tolist() == (np.asarray(V) * k).tolist()
    T = pc.TriangularMatrix(2, has_diagonal=True)
    T[0, 0] = 1e-300
    r = (1e300 * T) * 1e10
    assert isinstance(r, pc.TriangularMatrix) and np.asarray(r)[0, 0] == 1e10
    # A view that reads inf is written out before the next factor: NumPy's inf.
    with np.errstate(all="ignore"):
        assert np.asarray((pc.matrix(np.array([[1e300]])) * 1e10) * 1e-20)[0, 0] == np.inf
    # One that stays in range keeps the fold.
    assert np.isclose(np.asarray((pc.matrix(np.array([[1e280]])) * 1e10) * 1e-20)[0, 0], 1e270)


def test_a_view_whose_factor_leaves_the_range_reduces_and_multiplies_its_values():
    # The factor was applied once to a sum or product of the stored values (a BLAS
    # alpha): column sums of 1e10 * [[-1e300], [1e300]] were 0 (values -inf + inf: nan),
    # (0 * M) @ (0 * M) nan, 1e-300 * M @ B inf, max of M * 0 with -inf 0, T * inf sums inf.
    with np.errstate(all="ignore"):
        V = pc.matrix(np.array([[-1e300, 1.0], [1e300, 2.0]])) * 1e10
        e = np.asarray(V)
        for ax in (0, 1):
            assert np.array_equal(np.asarray(V.sum(axis=ax)), e.sum(axis=ax), equal_nan=True)
        Z = pc.matrix(np.array([[-np.inf, 1.0], [2.0, 3.0]])) * 0.0
        assert np.isnan(pc.max(Z)) and np.isnan(pc.min(Z))
        B = pc.matrix(np.full((2, 2), 1e300))
        assert np.asarray((0 * B) @ (0 * B)).tolist() == [[0.0, 0.0], [0.0, 0.0]]
        W, D = 1e-300 * B, pc.matrix(np.array([[1e10, 0.0], [0.0, 1.0]]))
        assert np.allclose(np.asarray(W @ D), np.asarray(W) @ np.asarray(D))
        T = pc.TriangularMatrix(3, has_diagonal=True)
        T[0, 0], T[0, 1], T[1, 1] = 1.0, 2.0, -1.0
        R = T * np.inf
        for ax in (0, 1):
            assert np.array_equal(np.asarray(R.sum(axis=ax)), np.asarray(R).sum(axis=ax), equal_nan=True)


def test_the_norm_of_a_scaled_identity_is_the_sum_of_squares_as_numpy():
    # norm(identity(2) * 1e300) was 1.414e300 (|f| sqrt(k)) where NumPy and the equal
    # diagonal give inf (f^2 overflows); * 1e-300 gave 1.414e-300, NumPy 0.
    with np.errstate(all="ignore"):
        for f in (1e300, 1e-300, 3.0, -2.0):
            for X in (pc.identity(2) * f, pc.identity([2, 3]) * f):
                assert pc.norm(X) == np.linalg.norm(np.asarray(X)), (f, X.shape)
            assert pc.norm(pc.identity(2) * f) == pc.norm(pc.diag(pc.vector([1.0, 1.0])) * f)


def test_eigvals_arnoldi_raises_for_an_inf_or_nan_element_on_every_route():
    # The dense route of a small problem returned nan values silently (an
    # antisymmetric or general 3 x 3 with inf), and Arnoldi on a general 300 x 300 one raised
    # "UpperHessenbergSchur: Schur decomposition failed". The symmetric and antisymmetric
    # iterative routes already raised: one message family everywhere now.
    a = np.array([[0, 1.0, 2], [-1, 0, np.inf], [-2, -np.inf, 0]])
    b = np.random.default_rng(0).standard_normal((300, 300))
    b = b - b.T
    b[3, 7], b[7, 3] = np.inf, -np.inf
    for m in (a, np.triu(np.abs(a)) + np.eye(3), b, np.abs(b) + np.triu(np.ones((300, 300))), np.abs(b)):
        with pytest.raises(RuntimeError, match="inf or nan"):
            pc.eigvals_arnoldi(pc.matrix(m), 2)
    c = np.zeros((300, 300))
    c[0, 1] = np.nan
    with pytest.raises(RuntimeError, match="inf or nan"):
        pc.eigvals_arnoldi(pc.matrix(c + np.diag(np.arange(300.0))), 2)


def test_eigvals_skew_and_eig_skew_raise_for_an_infinite_element():
    # An exactly skew-symmetric matrix with inf (A[0, 1] = inf, A[1, 0] = -inf) gave nan
    # eigenvalues without an error (?heevd returns info 0). NumPy's eigvalsh / eigh raise there.
    # Catalog 642: through the top-k solver, its error (as eig with k), naming the entry.
    for n in (4, 400):  # (the dense route; the block solver's products)
        a = np.zeros((n, n))
        a[0, 1], a[1, 0] = np.inf, -np.inf
        a[2, 3], a[3, 2] = 1.0, -1.0
        M = pc.matrix(a)
        with pytest.raises(RuntimeError, match="eigvals_skew: .*(inf or nan|not finite)"):
            pc.eigvals_skew(M, 2)
        with pytest.raises(RuntimeError, match="eig_skew: .*(inf or nan|not finite)"):
            pc.eig_skew(M, 2)


def test_a_scaled_skew_hermitian_view_casts_to_a_real_dtype():
    # (inf * S).astype("float32") of a skew-Hermitian S raised "Diagonal of an
    # antisymmetric matrix must be zero": the direct cast read the diagonal's real part as
    # 0 * inf = nan. That real part is a structural zero (24b), as .copy().astype gives.
    S = pc.SkewHermitianMatrix(3)
    S[0, 1], S[1, 2], S[0, 0], S[2, 2] = 2 + 1j, 3, 1j, -2j
    for V in (np.inf * S, S * np.inf, 2.5 * S, S.conj(), -S):
        want = V.copy()
        for dt in ("float32", "float64", "float16"):
            r = V.astype(dt)
            assert isinstance(r, pc.AntiSymmetricMatrix), type(r).__name__
            np.testing.assert_array_equal(pc.to_numpy(r), pc.to_numpy(want.astype(dt)))
            assert (np.diagonal(pc.to_numpy(r)) == 0).all()


def test_a_scaled_identity_power_keeps_its_class_past_the_factor_range():
    # matrix_power(s * I, k) became a DenseMatrix once s**k left the double range
    # (2**600 squared: inf; 2**-600 squared: 0); the values were right. The identity rule's
    # composed factor is NumPy's diagonal product; the zeros are structural (0 where NumPy's
    # third power has inf * 0 = nan: the structural-zero rule). Complex only to k = 2: complex
    # infinities are not R1.
    for dtype, powers in (("float64", (2, 3, 4)), ("complex128", (2,))):
        for s in (2.0**600, 2.0**-600, 1e308, -(2.0**600)):
            I = pc.identity(3, dtype) * s
            ref = np.eye(3, dtype=dtype) * s
            with np.errstate(all="ignore"):
                for k in powers:
                    r = pc.matrix_power(I, k)
                    assert type(r).__name__ == "IdentityMatrix", (dtype, s, k)
                    got, want = pc.to_numpy(r), np.linalg.matrix_power(ref, k)
                    assert np.array_equal(np.diagonal(got), np.diagonal(want), equal_nan=True), (dtype, s, k)
                    assert np.all(got[~np.eye(3, dtype=bool)] == 0), (dtype, s, k)
                p = I @ I
                assert type(p).__name__ == "IdentityMatrix"
                assert np.array_equal(pc.to_numpy(p), ref @ ref, equal_nan=True)


def test_float16_axis_sums_and_products_of_a_non_finite_factor_view_read_its_values():
    # (M16 * inf).sum(axis=0) was [inf, -inf] (the factor applied after the sum;
    # NumPy [inf, nan]); the float16 matrix-vector route carried the factor through the sum.
    import warnings
    a = np.array([[1, -1, 0], [2, 0, 3], [-4, 5, 0]], dtype=np.float16)
    M = pc.matrix(a)
    v = np.array([1, 2, 0], dtype=np.float16)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in (np.inf, -np.inf, np.nan):
            ref = a * np.float16(s)
            for axis in (0, 1):
                got = pc.to_numpy((M * s).sum(axis=axis))
                assert np.array_equal(got, ref.sum(axis=axis), equal_nan=True), (s, axis)
            got = pc.to_numpy((M * s) @ pc.vector(v))
            assert np.array_equal(got, ref @ v, equal_nan=True), s
            # A structured float16 view keeps its structural zeros (0, the float32 route's).
            T16 = pc.TriangularMatrix(3, "float16", has_diagonal=True)
            T32 = pc.TriangularMatrix(3, "float32", has_diagonal=True)
            for i in range(3):
                for j in range(i, 3):
                    T16[i, j] = T32[i, j] = float(a[i, j])
            want = pc.to_numpy((T32 * s) @ pc.vector(v.astype(np.float32))).astype(np.float16)
            assert np.array_equal(pc.to_numpy((T16 * s) @ pc.vector(v)), want, equal_nan=True), s


def test_the_eigensolvers_fresh_residual_check_raises_when_it_fails():
    # R1 9(c): every value eigvals_arnoldi returns for a symmetric or antisymmetric matrix is
    # checked with a fresh product; with the check disabled the suite passed. The test hook
    # multiplies by A + offset I in the check only, so the check must raise. (A fresh matrix
    # each call: the derived-value cache keeps a result.)
    rng = np.random.default_rng(11)
    g = rng.standard_normal((300, 300))
    for sym in (g + g.T, g - g.T):
        assert len(pc.eigvals_arnoldi(pc.matrix(sym), 4)) == 4
        old = pc._native._set_eigen_check_offset(1e-3)
        try:
            with pytest.raises(RuntimeError, match="failed its residual check"):
                pc.eigvals_arnoldi(pc.matrix(sym), 4)
        finally:
            pc._native._set_eigen_check_offset(old)
        assert len(pc.eigvals_arnoldi(pc.matrix(sym), 4)) == 4


@pytest.mark.parametrize("dt", ["float32", "float64", "complex64", "complex128", "int32", "float16"])
@pytest.mark.parametrize("n", [1, 5, 300, 1001])
def test_a_triangular_solve_reads_the_stored_rows(dt, n):
    # Catalog 593: a triangle was written out dense for ?trsm, which read it a block of columns at
    # a time (a 4.2 GB float32 file at 1.2x the memory: 181 s, 133 GB read). A thin right-hand
    # side is now a substitution over the stored rows (blocks of 256 rows: n = 300 and 1001 cross
    # them), upper bottom-up, lower (a transposed triangle) top-down; another dtype or a view as a
    # packed copy in the solve's dtype.
    rng = np.random.default_rng(n)
    u = np.triu(rng.random((n, n)) - 0.5) + 2 * np.eye(n)
    if dt.startswith("complex"):
        u = u + 1j * np.triu(rng.random((n, n)) - 0.5)
    if dt == "int32":
        u = np.triu(rng.integers(-3, 4, (n, n))) + 8 * np.eye(n)
    u = u.astype(dt)
    T = pc.triu(pc.matrix(u))
    ref = u.astype(np.complex128 if dt.startswith("complex") else np.float64)
    single = dt in ("float32", "complex64", "float16")
    tol = 2e-3 if single else 1e-10
    views = [(T, ref), (T.T, ref.T), (T * 2, 2 * ref)]
    if dt.startswith("complex"):
        views.append((T.conj(), ref.conj()))
    for k in (None, 3):
        b = rng.random(n) if k is None else rng.random((n, k))
        for M, a in views:
            pc._native._debug_kernel_log_start()
            try:
                x = np.asarray(pc.solve_triangular(M, b))
            finally:
                log = list(pc._native._debug_kernel_log_stop())
            assert "cpu.solve.packed_triangular" in log and "cpu.solve.trsm" not in log
            want = np.linalg.solve(a, b)
            assert x.shape == want.shape
            np.testing.assert_allclose(x, want, rtol=tol, atol=tol * np.abs(want).max())


def test_a_zero_on_any_diagonal_position_of_a_triangle_is_a_singular_solve():
    """solve / solve_triangular raise NumPy's singular error for a zero pivot at every position,
    the first and the last included, on a triangle, its transpose and a diagonal."""
    n = 5
    for dt in ("float64", "complex128"):
        for z in range(n):
            u = np.triu(np.arange(1.0, n * n + 1).reshape(n, n)).astype(dt)
            u[z, z] = 0
            T = pc._native._pack_as(pc.matrix(u), "triangular", has_diagonal=True)
            d = np.arange(1.0, n + 1).astype(dt)
            d[z] = 0
            for M in (T, T.T, pc.diag(d)):
                for f in (pc.solve, pc.solve_triangular):
                    with pytest.raises(np.linalg.LinAlgError, match="Singular"):
                        f(M, np.ones((n, 2)))


def test_a_determinant_is_not_derived_from_one_that_underflowed():
    # det(f * A) is derived from a cached det(A) as f^n det(A); a det(A) that underflowed to -0.0
    # or a subnormal had lost the digits f^n brings back: det(2.5 * A) gave -0.0 where it is
    # ~1e106, and from a subnormal a value 1.1e-5 off. Computed afresh there.
    n = 1100
    q, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((n, n)))
    A = pc.matrix(0.5 * q)
    assert pc.det(A) == 0.0  # |det| = 2^-1100: below the subnormals
    want = np.linalg.det(1.25 * q)
    np.testing.assert_allclose(pc.det(2.5 * A), want, rtol=1e-8)
    np.testing.assert_allclose(pc.det(2.5 * A.T), want, rtol=1e-8)
    s = 10 ** (-320.0 / n)
    C = pc.matrix(s * q)
    assert 0.0 < abs(pc.det(C)) < 1e-300
    np.testing.assert_allclose(pc.det(1.4 * C), np.linalg.det(1.4 * s * q), rtol=1e-8)


def test_an_identity_with_an_infinite_factor_converts_with_structural_zeros():
    # Its reads and the export give the factor on the diagonal and 0 elsewhere; materialize, X + 0
    # and astype gave nan off the diagonal of a rectangular one (astype("int32"): INT_MIN
    # everywhere), and astype(complex) inf + nan i on a square one's diagonal.
    with np.errstate(all="ignore"):
        X = pc.identity((2, 3)) * np.inf
        want = to_np(X)
        np.testing.assert_array_equal(want, [[np.inf, 0, 0], [0, np.inf, 0]])
        np.testing.assert_array_equal(to_np(pc.materialize(X)), want)
        np.testing.assert_array_equal(to_np(X + 0), want + 0)
        np.testing.assert_array_equal(to_np(X.astype("int32")), want.astype(np.int32))
        Y = pc.identity(2) * np.inf
        np.testing.assert_array_equal(to_np(Y.astype("complex128")), to_np(Y).astype(np.complex128))


def test_inverting_a_singular_identity_or_diagonal_raises_at_every_position():
    """inv raises NumPy's singular error for 0 * I (the factor of an identity is its whole
    diagonal) and for a diagonal with a zero at any position, the first and the last included.
    Without the checks inv(0 * I) returned an identity of factor inf (nan for complex)."""
    n = 5
    for dt, pdt in (("float64", "float64"), ("int32", "int32"), ("complex128", "complex128")):
        with pytest.raises(np.linalg.LinAlgError, match="singular"):
            pc.inv(pc.IdentityMatrix(n, dtype=pdt) * 0)
        for z in range(n):
            d = np.arange(1, n + 1).astype(dt)
            d[z] = 0
            D = pc.diag(d)
            assert type(D) is pc.DiagonalMatrix
            with pytest.raises(np.linalg.LinAlgError, match="singular"):
                pc.inv(D)


def test_lstsq_drops_singular_values_below_numpys_cutoff():
    """lstsq's cutoff is NumPy's rcond = eps * max(m, n): a 100 x 2 matrix with singular values
    1 and 1e-14 has rank 1, so x stays O(1) (eps * min(m, n) would keep the small value and give
    x ~ 1e14). float32 shares the line; its cast noise (~1e-6) is the size of the gap there."""
    rng = np.random.default_rng(0)
    U, _ = np.linalg.qr(rng.standard_normal((100, 2)))
    V, _ = np.linalg.qr(rng.standard_normal((2, 2)))
    b = rng.standard_normal((100, 1))
    A = U @ np.diag([1.0, 1e-14]) @ V.T
    want = np.linalg.lstsq(A, b, rcond=None)[0]
    assert np.abs(want).max() < 10
    np.testing.assert_allclose(to_np(pc.lstsq(pc.matrix(A), pc.matrix(b))), want, rtol=1e-6, atol=1e-8)


def test_folding_a_factor_keeps_the_overflow_and_underflow_the_view_shows():
    # Scalar factors fold into one view factor, which skipped what the view reads:
    # M * 1e200 of 1e200 reads inf, and (M * 1e200) * 1e-200 gave 1e200 (NumPy: inf); (v * 1e-200)
    # * 1e-200 reads 0, then * 1e300 gave 1e-100 (NumPy: 0). A view whose values leave the normal
    # range is written out before the next factor.
    import warnings

    m = np.array([[1e200, 2.0], [3.0, 4.0]])
    M = pc.matrix(m)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        np.testing.assert_array_equal(to_np((M * 1e200) * 1e-200), (m * 1e200) * 1e-200)
        np.testing.assert_array_equal(to_np((M * 1e200) / 2.0**600), (m * 1e200) / 2.0**600)
        v = np.array([1.0, 2.0])
        V = pc.vector(v)
        np.testing.assert_array_equal(to_np(((V * 1e-200) * 1e-200) * 1e300), ((v * 1e-200) * 1e-200) * 1e300)
        np.testing.assert_array_equal(to_np(((M * 1e-200) * 1e-200) * 1e300), ((m * 1e-200) * 1e-200) * 1e300)
        # In range: the chain still folds and is exact.
        np.testing.assert_array_equal(to_np((M * 2.0) * 0.5), m)


def test_a_causal_matrix_power_past_int64_is_uint64_on_every_route():
    # A non-negative power whose entries pass int64 came back uint64 from squaring
    # but raised "does not fit int64" from the capped route (an intermediate square past 64
    # bits). R1's rule: a non-negative result past int64 is uint64, exact; past uint64 raises.
    from math import comb

    from pycauset import synthetic

    C = synthetic.chain(70).C
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k in (29, 30, 33, 40, 41, 68):
            # paths of k steps from i to j in a chain: comb(j - i - 1, k - 1)
            top = comb(68, k - 1)
            if top >= 2**64:
                with pytest.raises(OverflowError, match="uint64"):
                    pc.matrix_power(C, k)
                continue
            r = pc.matrix_power(C, k)
            m = to_np(r)
            assert int(m[0, 69]) == top, k
            if top > 2**63 - 1:
                assert r.dtype == "uint64", (k, r.dtype)


def test_a_factor_carried_through_a_matrix_vector_product_does_not_overflow_on_its_own():
    # (k D) @ v formed D v before the factor: inf where NumPy's k D values times v
    # are finite (float32 diagonal 3e38; v @ (0.25 A) of a float64 dense 1.5e308).
    d = np.array([3e38, 1.0], dtype=np.float32)
    D = pc.diag(pc.vector(d))
    v = np.array([3.0, 1.0], dtype=np.float32)
    ref = np.diag(d * np.float32(0.25)) @ v
    np.testing.assert_allclose(to_np((0.25 * D) @ pc.vector(v)), ref, rtol=1e-6)
    np.testing.assert_allclose(to_np(pc.vector(v) @ (0.25 * D)), ref, rtol=1e-6)
    a = np.array([[1.5e308, 0.0], [0.0, 1.0]])
    w = np.array([3.0, 1.0])
    np.testing.assert_allclose(to_np(pc.vector(w) @ (0.25 * pc.matrix(a))), w @ (0.25 * a))
    np.testing.assert_allclose(to_np((0.25 * pc.matrix(a)) @ pc.vector(w)), (0.25 * a) @ w)


def test_a_factor_on_a_window_folds_only_within_its_dtype():
    # A window of a float32 matrix scaled twice had no stored magnitudes, so the fold
    # rule took the factors' product (1.0) and lost the overflow and underflow NumPy has.
    a = np.array([[3e38, 1.0], [2.0, 1e-30]], dtype=np.float32)
    m = pc.matrix(a)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        np.testing.assert_array_equal(to_np(m[0:2, 0:1] * 2.0 * 0.5), a[0:2, 0:1] * np.float32(2.0) * np.float32(0.5))
        # 1e-30 underflows to 0 as in NumPy; 1.0 within an ulp (the factors are folded).
        np.testing.assert_allclose(to_np(m[0:2, 1:2] * 1e-20 * 1e20), a[0:2, 1:2] * 1e-20 * 1e20, rtol=1e-6, atol=0)


def test_a_factor_carried_by_either_operand_of_an_integer_product_does_not_overflow():
    # int32 [[2]] @ (0.5 * [[1e308]]) was inf (the factor 0.5 applied after the
    # product 2e308); NumPy 1e308. The vector forms carried the vector's factor the same way.
    i = pc.matrix(np.array([[2]], dtype=np.int32))
    big = np.array([[1e308]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        np.testing.assert_array_equal(to_np(i @ (0.5 * pc.matrix(big))), [[1e308]])
        np.testing.assert_array_equal(to_np((0.5 * pc.matrix(big)) @ i), [[1e308]])
        v = 0.5 * pc.vector(np.array([1e308]))
        np.testing.assert_array_equal(to_np(i @ v), [1e308])
        np.testing.assert_array_equal(to_np(v @ i), [1e308])


def test_a_subnormal_python_float_with_half_precision_is_numpys_half_value():
    # float16 [60000, 1000, 1] * 1e-7 kept 1e-7 unrounded in the half-precision
    # product; NumPy rounds the Python float to float16 (1.192e-07) first.
    h = np.array([60000, 1000, 1], dtype=np.float16)
    with np.errstate(all="ignore"):
        ref = h * 1e-7
    np.testing.assert_array_equal(to_np(pc.vector(h) * 1e-7), ref)
    np.testing.assert_array_equal(to_np(pc.matrix(h.reshape(1, 3)) * 1e-7), ref.reshape(1, 3))


def test_a_float32_tol_below_its_precision_raises_at_every_size():
    # eigvals_arnoldi of a symmetric float32 matrix of n = 20 accepted tol=1e-8 (the
    # dense route for small input ran before the documented check); n = 40 raised.
    rng = np.random.default_rng(2770)
    s = rng.standard_normal((20, 20)).astype(np.float32)
    s = s + s.T
    for m in (pc.symmetric(s), pc.matrix(s)):
        with pytest.raises(ValueError, match="precision"):
            pc.eigvals_arnoldi(m, 1, tol=1e-8)


def test_skew_eigensolvers_name_a_nan_not_a_skew_symmetry_failure():
    # An AntiSymmetricMatrix holding nan was "not skew-symmetric (A[0, 1] != -A[1, 0])".
    a = pc.antisymmetric(np.array([[0.0, np.nan], [np.nan, 0.0]]))
    for f in (pc.eigvals_skew, pc.eig_skew):
        with pytest.raises(ValueError, match="nan"):
            f(a, 1)


def test_error_messages_name_the_problem_as_numpy_does():
    # norm(vector, 'fro') said "could not convert string to float"; inv of a singular
    # matrix said "solve: matrix is singular".
    for o in ("fro", "nuc"):
        with pytest.raises(ValueError, match="Invalid norm order"):
            pc.norm(pc.vector([3.0, 4.0]), o)
    with pytest.raises(np.linalg.LinAlgError, match="^Singular matrix"):
        pc.inv(pc.matrix(np.zeros((3, 3))))


def test_identity_products_keep_integer_factors_and_rounded_float_factors_exact():
    # An integer identity's factor product past 2**53 went through a double
    # ((2**31 + 1) * I @ (2**31 + 1) * I was off by one); 357: a rectangular float32 identity
    # with factor 1e20, A.T @ A, gave nan off the diagonal (inf * 0) where NumPy gives 0; 358:
    # I @ (0.1 * float16 identity) used 0.1, not the stored float16 value.
    k = 2**31 + 1
    sq = pc.identity(2, dtype="int64") * k
    for r in (sq @ sq, sq * sq):
        assert to_np(r).tolist() == [[k * k, 0], [0, k * k]]
    assert (sq @ sq)[0, 0] == k * k
    j = pc.identity([1, 2], dtype="int64") * k
    assert to_np(j.T @ j).tolist() == [[k * k, 0], [0, 0]]
    a = pc.identity([2, 3], dtype="float32") * 1e20
    with np.errstate(all="ignore"):
        want = np.asarray(to_np(a)).T @ np.asarray(to_np(a))
        assert np.array_equal(to_np(a.T @ a), want)
    h = pc.identity(2, dtype="float16") * 0.1
    assert (pc.identity(2, dtype="int32") @ h)[0, 0] == float(np.float16(0.1))


def test_factorizations_of_a_diagonal_or_identity_matrix_are_answered_from_its_diagonal():
    # Solve, lstsq, cholesky, lu, qr, eig, eigh and svd of a DiagonalMatrix or
    # IdentityMatrix wrote it out dense and ran LAPACK (svd at n = 3000 17.7 s, lstsq 6.4 s;
    # solve of a diagonal at n = 100,000 sized an 80 GB file), though the docs say they are
    # answered from the diagonal. The values are LAPACK's on that diagonal.
    d = np.array([3.0, -2.0, 0.5, -2.0, 3.0, 1.0, -7.0])
    b = np.array([1.0, -2.0, 3.0, 0.25, 5.0, -1.0, 2.0])
    D, a = pc.diag(d), np.diag(d)
    cases = {
        "solve.diagonal": lambda x: pc.solve(x, pc.matrix(b[:, None])),  # (a vector's result is
        "lstsq.diagonal": lambda x: pc.lstsq(x, pc.matrix(b[:, None])),  # converted after: its trace)
        "lu.diagonal": pc.lu, "qr.diagonal": pc.qr, "eig.diagonal": pc.eig, "eigh.diagonal": pc.eigh,
        "svd.diagonal": pc.svd,
    }
    for trace, f in cases.items():
        pc._native._debug_clear_kernel_trace()
        f(D)
        assert pc._native._debug_last_kernel_trace() == trace
    np.testing.assert_array_equal(np.asarray(pc.solve(D, pc.vector(b))), np.linalg.solve(a, b))
    np.testing.assert_allclose(np.asarray(pc.lstsq(D, pc.vector(b))), np.linalg.lstsq(a, b)[0], rtol=1e-15)
    w, v = pc.eigh(D)
    nw, nv = np.linalg.eigh(a)
    np.testing.assert_array_equal(np.asarray(w), nw)
    np.testing.assert_array_equal(np.asarray(v), nv)  # LAPACK's order of equal eigenvalues too
    w, v = pc.eig(D)
    np.testing.assert_array_equal(np.asarray(w), np.linalg.eig(a)[0])
    np.testing.assert_array_equal(np.asarray(v), np.eye(7))
    u, s, vt = pc.svd(D)
    np.testing.assert_array_equal(np.asarray(s), np.linalg.svd(a)[1])
    np.testing.assert_allclose(np.asarray(u) * np.asarray(s) @ np.asarray(vt), a, atol=1e-15)
    q, r = pc.qr(D)
    np.testing.assert_array_equal(np.asarray(q), np.eye(7))
    np.testing.assert_array_equal(np.asarray(r), a)
    p, low, up = pc.lu(D)
    assert np.array_equal(np.asarray(p), np.arange(7)) and np.array_equal(np.asarray(low), np.eye(7))
    np.testing.assert_array_equal(np.asarray(up), a)
    pc._native._debug_clear_kernel_trace()
    low = pc.cholesky(pc.diag(np.array([4.0, 9.0])))
    assert pc._native._debug_last_kernel_trace() == "cholesky.diagonal"  # (before the export's own)
    np.testing.assert_array_equal(np.asarray(low), np.diag([2.0, 3.0]))
    with pytest.raises(np.linalg.LinAlgError, match="positive definite"):
        pc.cholesky(D)
    with pytest.raises(np.linalg.LinAlgError, match="Singular matrix"):
        pc.solve(pc.diag(np.array([1.0, 0.0])), pc.vector(np.ones(2)))
    # A complex pivot: ?geqrf's reflector (NumPy's Q and R).
    z = np.array([1 + 1j, -2.0 + 0.5j, 3.0 + 0j])
    q, r = pc.qr(pc.diag(z))
    nq, nr = np.linalg.qr(np.diag(z))
    np.testing.assert_allclose(np.asarray(q), nq, atol=1e-15)
    np.testing.assert_allclose(np.asarray(r), nr, atol=1e-15)
    # The size the docs promise: no dense work buffer.
    n = 100_000
    x = pc.solve(pc.diag(np.arange(1.0, n + 1)), pc.vector(np.ones(n)))
    assert np.asarray(x)[[0, -1]].tolist() == [1.0, 1.0 / n]
    x = pc.solve(pc.identity(n) * 2.0, pc.vector(np.ones(n)))
    assert np.asarray(x)[[0, -1]].tolist() == [0.5, 0.5]


def test_qr_of_a_full_rank_matrix_has_numpys_signs_where_a_pivot_is_exactly_zero():
    # The LQ of the transposed buffer left +0 where NumPy's ?geqrf leaves -0 in a
    # subcolumn's leading entry, and the next reflector's sign follows it: a row of R (and a
    # column of Q) of this full-rank matrix was -1 times NumPy's.
    a = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]])
    for mode in ("reduced", "complete"):
        q, r = pc.qr(pc.matrix(a), mode)
        nq, nr = np.linalg.qr(a, mode)
        np.testing.assert_allclose(np.asarray(q), nq, atol=1e-15)
        np.testing.assert_allclose(np.asarray(r), nr, atol=1e-15)
    rng = np.random.default_rng(0)
    for _ in range(300):
        x = rng.integers(0, 2, (rng.integers(1, 6), rng.integers(1, 6))).astype(float)
        np.testing.assert_allclose(np.asarray(pc.qr(pc.matrix(x), "r")), np.linalg.qr(x, "r"), atol=1e-12)


def test_structured_matrices_times_a_factor_past_int64_keep_their_class():
    """identity(n, int8) * 2**63 (and a diagonal, symmetric, triangular or causal
    matrix times 2**63 or np.uint64(2**63), and -D of a uint64 diagonal
    holding 2**63) wrote a dense n x n uint64 result: 550 MB at n = 6000, where * 2**62 kept the
    class."""
    rng = np.random.default_rng(379)
    n = 6
    tri = pc._native._pack_as(pc.matrix(np.triu(rng.integers(0, 2, (n, n))).astype(np.uint8)), "triangular", True)
    big_diag = pc.diag(pc.vector(np.array([0, 1, 2**63, 3, 1, 0], np.uint64)))
    cases = [
        (pc.identity(n, dtype="int8"), 2**63, pc.DiagonalMatrix),
        (-1 * pc.identity(n, dtype="int8"), np.uint64(2**63), pc.DiagonalMatrix),
        (pc.identity(n, dtype="uint64"), 2**64 - 1, pc.DiagonalMatrix),
        (pc.diag(pc.vector(rng.integers(0, 2, n).astype(np.uint8))), 2**63, pc.DiagonalMatrix),
        (big_diag, -1, pc.DiagonalMatrix),
        (pc.symmetric(np.ones((n, n), np.uint8)), np.uint64(2**63), pc.SymmetricMatrix),
        (tri, 2**63, pc.TriangularMatrix),
        (tri.T, 2**63 + 7, pc.TriangularMatrix),
        (pc.causal_matrix(np.triu(rng.random((n, n)) < 0.5, 1)), 2**63, pc.TriangularMatrix),
    ]
    for m, f, cls in cases:
        want = np.asarray(m).astype(object) * int(f)
        for got in (m * f, f * m):
            assert isinstance(got, cls), (type(m).__name__, f, type(got).__name__)
            np.testing.assert_array_equal(np.asarray(got).astype(object), want)
    neg = -big_diag
    assert isinstance(neg, pc.DiagonalMatrix) and neg.dtype == "int64"
    np.testing.assert_array_equal(np.asarray(neg).astype(object), -np.asarray(big_diag).astype(object))


def test_scaled_causal_and_identity_products_take_the_dense_dtype_and_diagonal_norms_read_n():
    """(2 C) @ uint8 v was uint8 (NumPy and the dense copy int16; uint16 -> int32,
    uint32 -> int64, bool -> int32 for int8, and v @ (2 C) with uint64 v uint64 for int64).
    catalog 406: identity(int8) @ uint64 X was uint64 where a dense eye and `I * X` give int64.
    catalog 407: norm(D, 1 / -1 / inf / -inf) of a diagonal read all n^2 elements (10^6: 30 min)."""
    C = pc.causal_matrix(np.triu(np.ones((5, 5), dtype=bool), 1))
    for K in (2 * C, (2 * C).T, 300 * C, -3 * C):
        dense = pc.matrix(np.asarray(K))
        for vd in ("uint8", "uint16", "uint32", "uint64", "bool", "int8"):
            v = pc.vector(np.array([1, 0, 3, 1, 1]).astype(vd))
            for got, want in ((K @ v, dense @ v), (v @ K, v @ dense)):
                assert got.dtype == want.dtype
                assert np.asarray(got).tolist() == np.asarray(want).tolist()
    U = pc.matrix(np.ones((3, 3), np.uint64))
    u = pc.vector(np.array([1, 2, 3], dtype=np.uint64))
    for dt in ("int8", "int64"):
        identity = pc.identity(3, dtype=dt)
        eye = pc.matrix(np.eye(3, dtype=dt))
        assert (identity @ U).dtype == (eye @ U).dtype == "int64"
        assert (identity @ u).dtype == (eye @ u).dtype == "int64"
    assert (pc.identity(3, dtype="uint64") @ pc.matrix(np.eye(3, dtype=np.int8))).dtype == "int64"
    big = pc.vector(np.array([2**63, 1, 2], dtype=np.uint64))
    assert (pc.identity(3, dtype="int8") @ big).dtype == "uint64"  # (DType System 7)
    D = pc.diag(np.arange(10**6, dtype=np.int32))
    s = time.perf_counter()
    assert pc.norm(D, 1) == 999999.0 and pc.norm(D, -np.inf) == 0.0
    assert time.perf_counter() - s < 2.0
    d = np.array([3.0, -np.nan, -5.0])
    assert np.isnan(pc.norm(pc.diag(d), np.inf))


def test_skew_eigenvalues_check_int64_values_exactly():
    """eigvals_skew / eig_skew compared int64 elements as float64, so A[0, 1] =
    2**62 + 1 against A[1, 0] = -2**62 passed as skew-symmetric."""
    for a in ([[0, 2**62 + 1], [-2**62, 0]], [[0, 2**53 + 1], [-2**53, 0]], [[0, 2**63 - 1], [-2**63 + 2, 0]]):
        M = pc.matrix(np.array(a, np.int64))
        for f in (pc.eigvals_skew, pc.eig_skew):
            with pytest.raises(ValueError, match="not skew-symmetric"):
                f(M, 2)
    ok = pc.matrix(np.array([[0, 2**62], [-2**62, 0]], np.int64))
    assert np.allclose(np.sort(np.abs(np.asarray(pc.eigvals_skew(ok, 2)).imag)), [2.0**62, 2.0**62])


def test_a_p_norm_of_the_largest_float_follows_numpys_power():
    """norm(v, 0.5) of [DBL_MAX] was inf: MSVC's pow(1.34e154, 2) overflows where the
    square (NumPy's power for 2) is 1.7976931348623155e308. sqrt for 0.5, 1 / x for -1 too."""
    big = np.array([1.7976931348623157e308])
    assert pc.norm(pc.vector(big), 0.5) == np.linalg.norm(big, 0.5)
    rng = np.random.default_rng(3)
    v = rng.random(1000) * 10
    for p in (0.5, -1, 2, 3, 0.25):
        np.testing.assert_allclose(pc.norm(pc.vector(v), p), np.linalg.norm(v, p), rtol=1e-14)


def test_a_uint64_class_past_two_to_the_63_keeps_its_class_under_a_float_factor():
    """A uint64 diagonal, triangle or symmetric matrix holding values from 2^63 times
    (or over) a float or complex scalar came back dense: n x n for a diagonal (10^5: 80 GB).
    The values are NumPy's (uint64 converted to float64 first) either way."""
    u = np.array([1, 2**63, 3, 2**64 - 1], np.uint64)
    D = pc.diag(pc.vector(u))
    for k in (0.5, 1j, np.float32(0.25), np.inf):
        r = D * k
        assert type(r).__name__ == "DiagonalMatrix" and r.dtype == ("complex128" if k == 1j else "float64")
        np.testing.assert_array_equal(np.diag(np.asarray(r)), u * k if k != 1j else u.astype(np.complex128) * k)
    assert type(D / 2).__name__ == "DiagonalMatrix"
    S = pc.symmetric(np.array([[1, 2**63], [2**63, 0]], np.uint64))
    assert type(S * 0.5).__name__ == "SymmetricMatrix"


def test_top_k_eigenvectors_with_k():
    """The maintainer (2026-12-11): the top-k eigenvectors in R1, out of core as the top-k
    eigenvalues. pc.eigh / pc.eig with k return the k eigenpairs of largest magnitude from the
    block solver (symmetric, antisymmetric, the Pauli-Jordan iD) or Arnoldi (general real); the
    small-matrix dense route and the diagonal rule give vectors too; eigvalsh / eigvals with k the
    values (the same ones)."""
    rng = np.random.default_rng(11)
    n = 400
    S = rng.standard_normal((n, n))
    S = S + S.T
    w, V = pc.eigh(pc.matrix(S), k=6)
    assert w.dtype == "float64" and V.dtype == "float64"
    np.testing.assert_allclose(np.asarray(w), _topk_reference(S, 6, True), rtol=1e-6)
    _assert_eigenpairs(S, w, V, 6)
    # (eigvalsh's default tol is 1e-6, eigh's 1e-8: the values agree to about 1e-12.)
    np.testing.assert_allclose(np.asarray(pc.eigvalsh(pc.matrix(S), k=6)), np.asarray(w), rtol=1e-10)
    K = rng.standard_normal((n, n))
    K = K - K.T
    w, V = pc.eig(pc.matrix(K), k=6)
    assert w.dtype == "complex128" and V.dtype == "complex128"
    _assert_eigenpairs(K, w, V, 6)
    Vn = np.asarray(V)
    np.testing.assert_allclose(Vn[:, 1], Vn[:, 0].conj())  # +i mu, then -i mu: conjugate vectors
    G = rng.standard_normal((n, n))
    w, V = pc.eig(pc.matrix(G), k=5)
    np.testing.assert_allclose(np.sort(np.abs(np.asarray(w))), np.sort(np.abs(_topk_reference(G, 5, False))), rtol=1e-5)
    _assert_eigenpairs(G, w, V, 5)
    for M, f in ((S[:12, :12], pc.eigh), (K[:13, :13], pc.eig), (G[:9, :9], pc.eig)):  # the dense route
        w, V = f(pc.matrix(M), k=4)
        _assert_eigenpairs(M, w, V, 4, tol=1e-12)
    w, V = pc.eig(pc.diag(pc.vector(np.array([3.0, -5.0, 1.0, 4.0]))), k=2)
    np.testing.assert_array_equal(np.asarray(w), [-5, 4])
    np.testing.assert_array_equal(np.asarray(V).real, [[0, 0], [1, 0], [0, 0], [0, 1]])


def test_top_k_eigen_arguments_are_checked():
    rng = np.random.default_rng(3)
    G = pc.matrix(rng.standard_normal((50, 50)))
    S = pc.matrix(np.eye(50) + 0.0)
    with pytest.raises(ValueError, match="not exactly symmetric"):
        pc.eigh(G, k=3)
    with pytest.raises(ValueError, match="triangular"):
        pc.eig(pc.spacetime.MinkowskiDiamond(2).sprinkle(60, seed=1).C, k=3)
    with pytest.raises(TypeError, match="complex"):
        pc.eigh(pc.matrix(np.eye(50) * (1 + 1j)), k=3)
    with pytest.raises(TypeError, match="pass k"):
        pc.eigh(S, tol=1e-8)
    with pytest.raises(ValueError, match="exceeds"):
        pc.eigvalsh(S, k=51)
    with pytest.raises(ValueError, match="positive"):
        pc.eig(G, k=0)
    with pytest.raises(TypeError, match="integer"):
        pc.eig(G, k=2.5)  # (2.0 is a count: whole-number floats are)


def test_top_k_findings_of_the_first_sweep():
    """The first sweep of the top-k eigen functions (2026-12-11) found: (a) iD = 0 (a set with no
    relation) refused as "not Hermitian" (the zero matrix is symmetric too); (b) on the dense
    route of small matrices, the eigenvectors of zero eigenvalues of an antisymmetric matrix were
    a vector and its conjugate, the same real vector (not orthonormal); (c) there eigvalsh(k)
    differed from eigh(k) in the last digits (LAPACK's values-only mode, 2-5x faster: kept and
    documented, the values agree to rounding there); (d) a +- pair cut by k
    kept -l for iD (the documented order is ties positive first), and pairs equal only to
    rounding came negative first."""
    empty = pc.causet(matrix=pc.causal_matrix(np.zeros((6, 6), bool)))
    w, V = pc.eigh(pc.pauli_jordan(empty), k=3)
    np.testing.assert_array_equal(np.asarray(w), [0, 0, 0])
    for n, k in ((8, 8), (13, 10), (100, 100)):
        c = pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=4)
        A = np.asarray(pc.pauli_jordan(c))
        w, V = pc.eigh(pc.pauli_jordan(c).T, k=k)
        Vn = np.asarray(V)
        np.testing.assert_allclose(Vn.conj().T @ Vn, np.eye(k), atol=1e-10)
        wn = np.asarray(w)
        scale = np.abs(wn).max()
        for j in range(k):
            assert np.linalg.norm(A.T @ Vn[:, j] - wn[j] * Vn[:, j]) <= 1e-6 * abs(wn[j]) + 1e-12 * scale
        np.testing.assert_allclose(np.asarray(pc.eigvalsh(pc.pauli_jordan(c).T, k=k)), wn, rtol=0, atol=1e-12 * scale)
    c = pc.spacetime.MinkowskiDiamond(2).sprinkle(200, seed=1)
    w3 = np.asarray(pc.eigvalsh(pc.pauli_jordan(c), k=3))
    assert w3[0] > 0 and w3[1] == -w3[0] and w3[2] > 0
    assert np.asarray(pc.eigvals(0.5 * (c.C - c.C.T), k=3))[2].imag > 0
    rng = np.random.default_rng(1)
    q, _ = np.linalg.qr(rng.standard_normal((300, 300)))
    d = np.concatenate([[5, -5, 5, -5], rng.uniform(-1, 1, 296)])
    S = (q * d) @ q.T
    w = np.asarray(pc.eigh(pc.matrix((S + S.T) / 2), k=4)[0])
    np.testing.assert_allclose(w, [5, 5, -5, -5])
    assert list(np.sign(w)) == [1, 1, -1, -1]


def test_top_k_a_tie_at_the_cut_at_the_default_tol_is_positive_first():
    # +-10, +-9, +-8 and 40 smaller: at tol = 1e-6 the Ritz values are good to about 2.5e-11,
    # past the 1e-12 tie test, and the partner at the cut was never made to converge: k = 1
    # gave [-10], k = 5 ended with -8 (numerics analysis). Ties are judged by error bounds now.
    vals = np.concatenate([[10, -10, 9, -9, 8, -8], np.linspace(5, 0.1, 40)])
    for n in (1000, 2000):
        Q = np.linalg.qr(np.random.default_rng(3).standard_normal((n, len(vals))))[0]
        S = (Q * vals) @ Q.T
        M = pc.matrix(0.5 * (S + S.T))
        for k, want in ((1, [10]), (3, [10, -10, 9]), (5, [10, -10, 9, -9, 8])):
            for tol in (1e-6, 1e-10):
                w = np.asarray(pc.eigvalsh(M, k=k, tol=tol))
                np.testing.assert_allclose(w, want, rtol=1e-9)
                assert list(np.sign(w)) == list(np.sign(want))
                assert list(np.sign(np.asarray(pc.eigh(M, k=k, tol=tol)[0]))) == list(np.sign(want))


def test_top_k_findings_of_the_independent_tester():
    """The independent tester of the top-k eigen functions (2026-12-11): a dense iD = 1j * K (not a
    closure) refused although the message described it as accepted; k = 1 on a symmetric +-l pair
    returned -l (the solver cut the near-tie before the documented order applied); tol >= 1
    accepted, returning values that were not eigenvalues."""
    rng = np.random.default_rng(3)
    K = rng.standard_normal((80, 80))
    K = K - K.T
    ref = np.asarray(pc.eigvalsh(1j * pc.antisymmetric(K), k=4))
    for M in (pc.matrix(1j * K), 1j * pc.matrix(K), pc.hermitian(1j * K)):
        np.testing.assert_allclose(np.asarray(pc.eigvalsh(M, k=4)), ref, rtol=1e-9)
    S = K @ K.T
    np.testing.assert_allclose(np.asarray(pc.eigvalsh(pc.matrix(S.astype(complex)), k=3)),
                               np.asarray(pc.eigvalsh(pc.matrix(S), k=3)), rtol=1e-9)
    with pytest.raises(TypeError, match="all real or all imaginary"):
        pc.eigvalsh(pc.matrix(S + 1j * K), k=3)
    B = rng.standard_normal((20, 20))
    A = np.block([[0 * B, B], [B.T, 0 * B]])  # eigenvalues in exact +-l pairs, equal to rounding
    assert np.asarray(pc.eigvalsh(pc.matrix(A), k=1))[0] > 0
    for tol in (1.0, 10.0, 0.0):
        with pytest.raises(ValueError, match="tol"):
            pc.eigvalsh(pc.matrix(S), k=3, tol=tol)


@pytest.mark.parametrize("diag", [[np.inf, 0.0], [0.0, np.inf], [-np.inf, 0.0, 2.0], [complex(np.inf, 0), 0j]])
def test_det_of_an_inf_and_a_zero_pivot_is_zero(diag):
    """An exact zero pivot makes the determinant 0 wherever it sits, as NumPy (LAPACK info > 0);
    the product of the pivots alone gives inf * 0 = nan."""
    a = np.diag(np.array(diag))
    assert np.linalg.det(a) == 0
    for m in (pc.matrix(a), pc.matrix(np.triu(a))):
        assert pc.det(m) == 0
        assert pc.slogdet(m)[1] == -np.inf


def test_det_with_a_nan_pivot_stays_nan():
    assert np.isnan(pc.det(pc.matrix(np.diag([np.nan, 0.0]))))


@pytest.mark.parametrize("dt", [np.complex64, np.complex128])
@pytest.mark.parametrize("structure", ["dense", "triangular", "antisymmetric", "diagonal"])
def test_a_new_factor_folds_into_a_complex_view_only_where_the_fold_is_exact(dt, structure):
    # Issue #100 (1): (M * 2) * 0.5 of a complex M holding -inf + 0j folded the factors into one
    # (x1.0) and read -inf + 0j. NumPy multiplies twice, each real factor as k + 0j: (-inf + 0j) * 2
    # is -inf + nan j, then * 0.5 nan + nan j. A fold is exact only where every value the view can
    # hold gives the same value both ways; otherwise the view is written out and the new factor
    # applied to its values. Finite values with a non-finite factor too: 1j * inf as one factor is
    # nan + inf j, so ((M * 1j) * inf) read nan + nan j everywhere.
    a = np.array([[-np.inf + 0j, 1 + 2j, 3 - 1j], [0, np.inf + 1j, 2j], [0, 0, np.nan + 1j]], dtype=dt)
    finite = np.array([[1 + 1j, 2 - 1j, 0.5j], [0, 3, 1 - 2j], [0, 0, -2 + 1j]], dtype=dt)
    shape = {"dense": lambda x: x, "triangular": np.triu, "diagonal": lambda x: np.diag(np.diag(x)),
             "antisymmetric": lambda x: np.triu(x, 1) - np.triu(x, 1).T}[structure]
    with np.errstate(all="ignore"):
        # (Not the factors 1 and -1: x * 1 is x and x * -1 is -x here, documented.)
        nonfinite = (np.inf, -np.inf, complex(np.inf, 1), complex(1, np.inf), np.nan)
        for values, f0s, ks in ((a, (2, -2, 2.5, 1j), (0.5, 2, -0.5, 0.4, 1j)),
                                (finite, (2, -2, 1j), nonfinite)):
            x = shape(values)
            M = pc.matrix(x) if structure == "dense" else pc._native._pack_as(pc.matrix(x), structure, True)
            # (A structural zero times anything is 0: ViewValue.hpp's structural_zero.)
            structural = {"dense": np.zeros((3, 3), bool), "triangular": np.tri(3, k=-1, dtype=bool),
                          "diagonal": ~np.eye(3, dtype=bool), "antisymmetric": np.eye(3, dtype=bool)}[structure]
            for f0 in f0s:
                for k in ks:
                    want = np.where(structural, 0, (x * dt(f0)) * dt(k))
                    np.testing.assert_array_equal(to_np((M * f0) * k), want, err_msg=f"({structure} * {f0}) * {k}")


def test_catalog_191_complex_cholesky_with_an_infinite_off_diagonal_is_numpys():
    """?potrf('L') on the column-major A, as NumPy: inf + 0j below the pivot, not 'U' on A^T's
    inf + nan j (catalog 191). Finite float64 / complex128 factors are NumPy's to the last bits (each
    has an OpenBLAS of its own: with NumPy 2.6 on Windows 60 of 1,600 values differ by up to 2.2e-16)."""
    import warnings

    h = np.array([[4, np.inf], [np.inf, 9]], dtype=complex)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = np.asarray(pc.cholesky(pc.matrix(h)))
    # (Stated, not NumPy's: NumPy 2.6 on Windows raises "not positive definite" for this input.)
    want = np.array([[2, 0], [np.inf, np.nan]], dtype=complex)
    np.testing.assert_array_equal(got.view(np.float64)[:, :3], want.view(np.float64)[:, :3])  # inf + 0j
    assert np.isnan(got[1, 1])
    rng = np.random.default_rng(0)
    for dtype in ("float64", "complex128"):
        for n in (2, 5, 40):
            x = rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if dtype == "complex128" else 0)
            a = (x @ x.conj().T + n * np.eye(n)).astype(dtype)
            want = np.linalg.cholesky(a)
            tol = 8 * np.finfo(np.float64).eps * np.abs(want).max()
            np.testing.assert_allclose(np.asarray(pc.cholesky(pc.matrix(a))), want, rtol=0, atol=tol)


def test_topk_tol_below_the_rounding_floor_warns():
    # eigvalsh(iD, k=10, tol=1e-15) at n = 3000 returned silently, its residuals held to the
    # solver's floor 64 eps sqrt(n) (7.8e-13 of the largest value) instead of tol.
    rng = np.random.default_rng(6)
    a = rng.standard_normal((400, 400))
    S = pc.symmetric(a + a.T)
    with pytest.warns(pc.PyCausetWarning, match=r"tol=1e-15 is below the solver's rounding floor for n=400"):
        pc.eigvalsh(S, k=3, tol=1e-15)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pc.eigvalsh(S, k=3, tol=1e-10)
        pc.eigvalsh(S, k=3)


@pytest.mark.parametrize("dtype", ["float64", "complex128", "float32", "complex64"])
def test_eigh_and_svd_vectors_are_numpys(dtype):
    # eigh and svd call LAPACK on NumPy's layout (a column-major copy, ?syevd / ?heevd with
    # UPLO='L', ?gesdd on the m x n matrix). In double precision the vectors are NumPy's, signs
    # included (the transposed route flipped about half of them); bit for bit needs the same
    # LAPACK build. In single precision NumPy's bundled OpenBLAS and the engine's differ in the
    # last digits, and a vector's sign can follow them (about 1 in 5 random cases): the check
    # there is each vector up to its sign (a unit phase for complex ones).
    rng = np.random.default_rng(11)
    cplx = dtype.startswith("complex")
    single = dtype in ("float32", "complex64")
    tol = 1e-3 if single else 1e-10

    def draw(*shape):
        x = rng.standard_normal(shape)
        return (x + 1j * rng.standard_normal(shape) if cplx else x).astype(dtype)

    def same_columns(got, want, atol):
        if single:  # each column up to a unit factor: the phase of its inner product with NumPy's
            p = np.sum(got.conj() * want, axis=0)
            got = got * (p / np.where(np.abs(p) > 0, np.abs(p), 1))
        np.testing.assert_allclose(got, want, atol=atol)

    for n in (3, 7, 40):
        a = draw(n, n)
        a = (a + a.conj().T) / 2
        w, v = pc.eigh(pc.matrix(a))
        W, V = np.linalg.eigh(a)
        np.testing.assert_allclose(to_np(w), W, atol=tol * n)
        same_columns(to_np(v), V, tol * n)
    for m, n in ((6, 6), (9, 4), (4, 9)):
        b = draw(m, n)
        for full in (True, False):
            U, S, Vh = pc.svd(pc.matrix(b), full_matrices=full)
            u, s, vh = np.linalg.svd(b, full_matrices=full)
            k = min(m, n)  # the columns past k of a full U / rows of Vh are any orthonormal completion
            np.testing.assert_allclose(to_np(S), s, atol=tol * n)
            same_columns(to_np(U)[:, :k], u[:, :k], tol * n)
            same_columns(to_np(Vh)[:k].conj().T, vh[:k].conj().T, tol * n)


@pytest.mark.parametrize(
    "kind", ["symmetric", "complex_symmetric", "hermitian", "skew_hermitian", "antisymmetric", "hilbert"]
)
def test_inverse_of_a_symmetric_class_is_backward_stable_in_its_class(kind):
    # inv of the symmetric family keeps the class. It kept one half of an LU inverse, whose residual
    # is small on one side only: at condition 1e10 the residual was 1e7 times the dense inverse's,
    # and the halves' mean still lost 1e4 on the Hilbert matrix (condition 1e19). Symmetric,
    # Hermitian and skew-Hermitian now use LAPACK's ?sytri / ?hetri (SciPy's inv: 9.7 n eps on
    # Hilbert 33, ?sytri 0.006); antisymmetric keeps the mean of the LU halves.
    rng = np.random.default_rng(31)
    n = 34
    eps = np.finfo(np.float64).eps
    if kind == "antisymmetric":
        s = rng.standard_normal((n, n))
        a = s - s.T
        m = pc.antisymmetric(a)
    elif kind == "hilbert":
        n = 33
        i = np.arange(1, n + 1)
        a = 1.0 / (i[:, None] + i[None, :] - 1)
        m = pc.symmetric(a)
    else:
        cplx = kind != "symmetric"
        z = rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if cplx else 0)
        q, _ = np.linalg.qr(z)
        if kind == "complex_symmetric":
            a = (q * np.logspace(0, -10, n)) @ q.T
            a = (a + a.T) / 2
        else:
            a = (q * np.logspace(0, -10, n)) @ q.conj().T
            a = (a + a.conj().T) / 2
        m = pc.hermitian(a) if kind in ("hermitian", "skew_hermitian") else pc.symmetric(a)
        if kind == "skew_hermitian":
            a, m = 1j * a, 1j * m

    def residual(x):
        e = np.eye(n)
        side = min(np.linalg.norm(a @ x - e), np.linalg.norm(x @ a - e))
        return side / (np.linalg.norm(a) * np.linalg.norm(x) * n * eps)

    xi = pc.inv(m)
    assert type(xi).__name__ == type(pc.materialize(m)).__name__
    x = to_np(xi)
    assert residual(x) <= 10
    if kind != "hilbert":  # (condition 1e19: no forward accuracy to compare)
        np.testing.assert_allclose(x, np.linalg.inv(a), rtol=0, atol=1e-4 * np.abs(x).max())


def test_inverse_of_a_symmetric_class_with_a_nan_is_numpys_and_zeros_are_positive():
    # An inf or nan element takes the LU solve (NumPy's values: nans, no "Singular" raise), and
    # ?sytri's negated zeros come out +0.0 as in NumPy's inverse.
    x = to_np(pc.inv(pc.symmetric(np.array([[np.nan, 1.0], [1.0, 2.0]]))))
    assert np.isnan(x[0, 0])
    z = to_np(pc.inv(pc.symmetric(np.array([[2.0, 0.0], [0.0, 4.0]]))))
    np.testing.assert_array_equal(z, [[0.5, 0.0], [0.0, 0.25]])
    assert not np.signbit(z).any()


@pytest.mark.parametrize("n", [1, 3, 33])
def test_inverse_of_an_odd_antisymmetric_class_is_singular(n):
    # det A = det A^T = (-1)^n det A: an odd antisymmetric matrix is singular by its class, whatever
    # its rounding (the LU inverse of a float one is a number of size 1e16, not an inverse).
    a = np.triu(np.random.default_rng(n).standard_normal((n, n)), 1)
    with pytest.raises(np.linalg.LinAlgError, match="Singular matrix"):
        pc.inv(pc.antisymmetric(a - a.T))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("view", ["stored", "window"])
def test_topk_finds_every_copy_of_a_repeated_eigenvalue(dtype, view):
    # Catalog 641: an operator without a block product (float32, a window, a small closure) ran
    # the top-k solver from one start vector, whose Krylov space holds one direction of each
    # eigenspace: of 10, 10, -10, 7, -6 it returned 10, -10, 7 for k = 3. Blocks of 4 everywhere.
    warnings.simplefilter("ignore", pc.PyCausetWarning)
    for seed in range(3):
        rng = np.random.default_rng(seed)
        n = 401
        d = np.concatenate([[10, 10, -10, 7, -6.0], rng.uniform(-1.8, 1.8, n - 5)])
        q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        a = (q * d) @ q.T
        a = ((a + a.T) / 2).astype(dtype)
        m = pc.matrix(a)
        if view == "window":
            pad = np.zeros((n + 1, n + 1), dtype)
            pad[1:, 1:] = a
            m = pc.matrix(pad)[1:, 1:]
        for k, want in ((2, [10, 10]), (3, [10, 10, -10]), (4, [10, 10, -10, 7])):
            got = np.asarray(to_np(pc.eigvalsh(m, k=k)), float)
            np.testing.assert_allclose(got, want, rtol=0, atol=1e-3)


def test_topk_finds_more_copies_than_its_block_sees():
    # Catalog 641 / 258: blocks of 4 see 4 copies; a value with 4 converged copies gets 4 fresh
    # directions (a probe), until fewer copies than the block sees show. 5, 6 and 9 copies; ten
    # values within 1e-9 of each other; iD of a product order (pairs of multiplicity 2).
    warnings.simplefilter("ignore", pc.PyCausetWarning)
    rng = np.random.default_rng(7)
    n = 300
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    for top in ([10.0] * 5, [10.0] * 6, [-10.0] * 9, list(1 + rng.uniform(-1e-9, 1e-9, 10))):
        d = np.concatenate([top, [0.7], rng.uniform(-0.5, 0.5, n - len(top) - 1)])
        a = (q * d) @ q.T
        got = np.asarray(to_np(pc.eigvalsh(pc.matrix((a + a.T) / 2), k=len(top))), float)
        np.testing.assert_allclose(np.sort(got), np.sort(top), rtol=0, atol=1e-6)
    # A cluster wider than the block next to other clusters (the review of PR 425): 5 or 9 copies
    # of -10 with a repeated +-9 filling the cut gave four -10s and 9 for k = 5, until a probe
    # had to grow as deep as the first solve before the cut counted as complete.
    for n2, copies, near, k in ((300, 5, 2, 5), (300, 9, 5, 5), (300, 9, 5, 9), (120, 6, 3, 7)):
        for seed in range(3):
            r2 = np.random.default_rng(seed)
            lam = r2.uniform(-5, 5, n2)
            lam[:copies] = -10
            lam[copies:copies + near] = 9
            lam[copies + near:copies + 2 * near] = -9
            q2, _ = np.linalg.qr(r2.standard_normal((n2, n2)))
            b = (q2 * lam) @ q2.T
            for dt in ("float64", "float32"):
                got = np.sort(np.asarray(to_np(pc.eigvalsh(pc.matrix(((b + b.T) / 2).astype(dt)), k=k)), float))
                want = np.sort(lam[np.argsort(-np.abs(lam), kind="stable")][:k])
                assert np.sum(np.isclose(got, -10, atol=1e-3)) == min(k, copies), (n2, copies, near, k, seed, dt, got)
                np.testing.assert_allclose(np.sort(np.abs(got)), np.sort(np.abs(want)), atol=1e-3)
    C = pc.synthetic.product_order([12, 12, 12]).C
    D = 0.5 * (C - C.T)
    ref = np.linalg.eigvalsh(0.5j * (to_np(C).astype(float) - to_np(C).astype(float).T))
    want = ref[np.argsort(-np.abs(ref), kind="stable")][:6]
    got = np.asarray(to_np(pc.eigvals(1j * D, k=6))).real
    np.testing.assert_allclose(np.sort(got), np.sort(want), rtol=1e-8)


def test_top_k_works_in_the_dtype_given_and_warns_for_single_precision():
    # Bror (2026-12-22): float32 in, float32 work (no silent promotion); dtype= asks for more,
    # and a single-precision top-k solve says so once (a PyCausetWarning naming dtype=). The
    # default tol: 1e-8 with eigenvectors in double precision, else 1e-6 (Bror, 2026-12-22).
    import warnings

    rng = np.random.default_rng(0)
    x = rng.standard_normal((300, 300))
    x = x + x.T
    x32 = x.astype(np.float32)
    w = np.linalg.eigvalsh(x32.astype(np.float64))
    ref = w[np.argsort(-np.abs(w))][:3]
    with pytest.warns(pc.PyCausetWarning, match='dtype="float64"'):
        single = np.asarray(pc.eigvalsh(pc.matrix(x32), k=3))
    np.testing.assert_allclose(single, ref, rtol=1e-5)
    # The answer in the work's precision, as the full solve's: float32 / complex64 values and
    # vectors from single-precision work (also dtype="float32" of float64 input), else double.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pc.PyCausetWarning)
        assert pc.eigvalsh(pc.matrix(x32), k=3).dtype == "float32"
        W, V = pc.eigh(pc.matrix(x32), k=3)
        assert (W.dtype, V.dtype) == ("float32", "float32")
        W, V = pc.eig(pc.matrix(x), k=3, dtype="float32")
        assert (W.dtype, V.dtype) == ("complex64", "complex64")  # eig: always complex
        assert pc.eigvals_arnoldi(pc.matrix(x32), 3).dtype == "float32"
        skew = pc.matrix(np.triu(x32, 1) - np.triu(x32, 1).T)
        assert pc.eigvals(skew, k=4).dtype == "complex64"
        np.testing.assert_allclose(np.asarray(pc.eigh(pc.matrix(x32), k=3)[0]), ref, rtol=1e-5)
    assert pc.eigvalsh(pc.matrix(x32), k=3, dtype="float64").dtype == "float64"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        double = np.asarray(pc.eigvalsh(pc.matrix(x32), k=3, dtype="float64"))
        np.testing.assert_allclose(double, ref, rtol=1e-12)
        W, V = pc.eigh(pc.matrix(x), k=2)  # float64: tol 1e-8, no warning
        W, V = np.asarray(W), np.asarray(V)
        assert np.abs(x @ V - V * W).max() <= 1e-8 * np.abs(W).max()
        np.testing.assert_allclose(np.asarray(pc.eigvals_arnoldi(pc.matrix(x32), 3, dtype="float64")), ref, rtol=1e-12)
        np.testing.assert_allclose(np.asarray(pc.eigvalsh(pc.matrix(x32), dtype="float64")), w, rtol=1e-12, atol=1e-12)
    with pytest.raises(TypeError, match="floating dtype"):
        pc.eigh(pc.matrix(x), k=2, dtype="int32")


def test_top_k_dtype_computes_the_cast_once_also_past_the_room():
    # dtype="float64" of a float32 matrix is astype's lazy cast: the structure check asks the
    # operand, and the block product computes the cast once (its storage's own plan: a file past
    # the memory limit, here 1 MB) and reads it as stored. The same values as the eager cast.
    rng = np.random.default_rng(2)
    x = rng.standard_normal((400, 400)).astype(np.float32)
    x = x + x.T
    want = np.asarray(pc.eigvalsh(pc.matrix(x.astype(np.float64)), k=4))
    old = pc.get_memory_limit()
    pc.set_memory_limit(1 << 20)
    try:
        native = pc._native
        native._debug_kernel_log_start()
        try:
            got = np.asarray(pc.eigvalsh(pc.matrix(x), k=4, dtype="float64"))
        finally:
            log = native._debug_kernel_log_stop()
    finally:
        pc.set_memory_limit(old)
    assert "cpu.block.gemm" in log and "cpu.block.pending_rows" not in log
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("n", [400, 800])
def test_arnoldi_values_only_are_checked_like_the_vectors(n):
    # A non-normal tridiagonal Toeplitz (2 on the diagonal, 1.5 above, 0.2 below; norm 3.7, real
    # eigenvalues in [0.9, 3.1]): eigvals(B, k=4) and eigvals_arnoldi(B, 4) returned Spectra's
    # converged values of modulus 28-30 with no error, where eig(B, k) refused them (its vectors'
    # fresh products were checked, the values-only calls' were not). Every value is checked now.
    b = np.diag(np.full(n, 2.0)) + np.diag(np.full(n - 1, 1.5), 1) + np.diag(np.full(n - 1, 0.2), -1)
    B = pc.matrix(b)
    norm = np.linalg.norm(b, 2)
    for call in (lambda: pc.eigvals(B, k=4), lambda: pc.eigvals_arnoldi(B, 4)):
        try:
            w = np.asarray(to_np(call()))
        except RuntimeError as e:
            assert "residual" in str(e)
        else:
            assert np.abs(w).max() <= norm * (1 + 1e-9)


@pytest.mark.parametrize("fn", ["eigvalsh", "eigh", "eigvals", "eig"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("k", [None, 1])
def test_real_dtype_for_complex_input_raises(fn, dtype, k):
    # Catalog 656: dtype="float64" on a complex Hermitian matrix took the real part silently, so
    # [[2, 1j], [-1j, 3]] gave 2, 3 (NumPy: 1.382, 3.618). A real dtype is refused for complex input.
    h = pc.matrix(np.array([[2, 1j], [-1j, 3]], dtype=np.complex64))
    kw = {} if k is None else {"k": k}
    with pytest.raises(TypeError, match="imaginary"):
        getattr(pc, fn)(h, dtype=dtype, **kw)
    if k is not None:  # top-k takes complex input whose values are all real or all imaginary only
        return
    w = getattr(pc, fn)(h, dtype="complex128")
    w = np.asarray(to_np(w[0] if isinstance(w, tuple) else w))
    want = np.linalg.eigvalsh(np.array([[2, 1j], [-1j, 3]]))
    assert np.all(np.min(np.abs(w[:, None] - want[None, :]), axis=1) < 1e-9)


def test_eigvals_arnoldi_real_dtype_for_complex_input_raises():
    with pytest.raises(TypeError, match="imaginary"):
        pc.eigvals_arnoldi(pc.matrix(np.array([[2, 1j], [-1j, 3]])), 1, dtype="float64")


def test_astype_complex_to_real_warns_as_numpy():
    # Catalog 656: NumPy's astype from complex to a real dtype gives ComplexWarning; it was silent.
    for x in (pc.matrix([[1j, 2]]), pc.vector([1j, 2])):
        with pytest.warns(np.exceptions.ComplexWarning):
            out = x.astype("float64")
        np.testing.assert_array_equal(to_np(out).ravel(), [0.0, 2.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pc.matrix([[1j, 2]]).astype("complex64")
        pc.matrix([[1j, 0]]).astype("bool")  # NumPy: no warning to bool


def test_the_skew_entries_take_the_top_k_solver_with_k():
    # Catalog 642: eigvals_skew / eig_skew solved the whole n x n -iA densely whatever k was
    # (n = 3,000, k = 4: 3.0 s against 0.085 s for eigvalsh(iD, k=4)), and under a memory limit
    # they refused with "use k" though k was given. Now through eig_topk: past a 4 MB limit
    # (the dense solve needs about 50 MB at n = 1,500) the products answer, the values equal
    # the dense spectrum's to rounding, the pairs exact, the vectors' residuals at the tolerance.
    rng = np.random.default_rng(5)
    x = rng.standard_normal((1500, 1500))
    a = x - x.T
    mu = np.linalg.eigvalsh(1j * a)  # ascending; A's eigenvalues are -i mu
    top = np.sort(np.abs(mu))[::-1][:4]
    old = pc.get_memory_limit()
    pc.set_memory_limit(4 << 20)
    try:
        w = np.asarray(pc.eigvals_skew(pc.matrix(a), 4))
        w2, v = pc.eig_skew(pc.matrix(a), 4)
    finally:
        pc.set_memory_limit(old)
    assert w.dtype == np.complex128 and np.all(w.real == 0)
    np.testing.assert_allclose(np.abs(w.imag), top, rtol=1e-12)
    assert w[0] == np.conj(w[1]) and w[2] == np.conj(w[3])
    v = np.asarray(v)
    for t in range(4):
        r = np.linalg.norm(a @ v[:, t] - np.asarray(w2)[t] * v[:, t])
        assert r <= 1e-9 * abs(np.asarray(w2)[t])
    # Single precision is read in double: the same values as the float64 matrix.
    w32 = np.asarray(pc.eigvals_skew(pc.matrix(a.astype(np.float32)), 4))
    assert w32.dtype == np.complex128


@requires_lazy  # (PYCAUSET_LAZY=0 writes P out: a stored class may hold nan, so it is read)
def test_eigvals_skew_of_the_pauli_jordan_matrix_does_not_read_it_to_check_skew_symmetry():
    """eigvals_skew(P, 10) at n = 1,000,000 (the maintainer's PC, 2026-12-24) spent 3 h 45 min
    of its 4 h 13 min checking, element by element, that P's real form C - C^T is antisymmetric,
    which it is by construction; the solve took 28 min. The structure checks (has_exact_structure,
    has_structure) answer from the class where its values are known finite (a closure)."""
    c = pc.spacetime.MinkowskiDiamond(2).sprinkle(600, seed=3)
    P = c.pauli_jordan()
    native = pc._native
    native._debug_kernel_log_start()
    try:
        w = np.asarray(pc.eigvals_skew(P, 4))
    finally:
        log = native._debug_kernel_log_stop()
    assert "has_exact_structure" not in log, log
    # The same shared check answers every caller: a tolerant structure test of a closure too.
    C = c.C
    for D, s in ((C + C.T, "symmetric"), (C - C.T, "antisymmetric")):
        native._debug_kernel_log_start()
        try:
            assert native._has_structure(D, s, 1e-9, 0.0)
        finally:
            log = native._debug_kernel_log_stop()
        assert "has_structure" not in log, (s, log)
    ref = np.linalg.eigvalsh(np.asarray(P))
    np.testing.assert_allclose(np.sort(np.abs(w.real if np.any(w.real) else w.imag))[::-1][:2],
                               np.sort(np.abs(ref))[::-1][:2], rtol=1e-9)
