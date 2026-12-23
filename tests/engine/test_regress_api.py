"""Regression tests of the API surface: argument checks, attributes, spellings."""
from __future__ import annotations

import warnings

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import to_np


def test_size_is_an_attribute_as_in_numpy():
    assert pc.zeros((2, 3)).size == 6
    assert pc.vector(np.arange(4.0)).size == 4


@pytest.mark.parametrize("n", [1, 5, 63, 64, 65, 130])
def test_3_4_C1_bit_dot_ignores_padding_bits(n):
    """Review 3.4 C-1: the bit dot counted the bits past n in the last word (~u sets them)."""
    u = pc.vector(np.zeros(n, bool))
    assert pc.dot(~u, ~u) == n and (~u) @ (~u) == n


@pytest.mark.parametrize("name", ["add", "subtract", "multiply", "divide"])
def test_3_8_C4_function_forms_compute_in_the_engine(name):
    """Review 3.8 C-4: pc.divide(ndarray, ndarray) computed in NumPy and returned an ndarray."""
    a = np.arange(1.0, 7.0).reshape(2, 3)
    b = np.full((2, 3), 2.0)
    for x, y in ((a, b), (pc.matrix(a), b), (a, pc.matrix(b)), (a, 2.0), (a.tolist(), b)):
        got = getattr(pc, name)(x, y)
        assert isinstance(got, pc.MatrixBase)
        np.testing.assert_allclose(np.asarray(got), getattr(np, name)(np.asarray(x), np.asarray(y)))
    with pytest.raises(TypeError, match="at least one operand"):
        getattr(pc, name)(2, 3)


def test_3_3_C6_vector_products_warn_about_float32_results():
    """Review 3.3 C-6 (vectors): v @ M, pc.dot and the NumPy-operand products did not warn that
    float32 and float64 operands give float32 (matrix products and vector + vector did)."""
    v32, v64 = pc.vector(np.ones(2), dtype="float32"), pc.vector(np.ones(2))
    m64 = pc.matrix(np.ones((2, 2)))
    products = {"v @ M": lambda: v32 @ m64, "dot": lambda: pc.dot(v32, v64), "v @ v": lambda: v32 @ v64,
                "v @ ndarray": lambda: v32 @ np.ones((2, 2)), "ndarray @ v": lambda: np.ones((2, 2)) @ v32,
                "M @ v": lambda: m64 @ v32}
    for name, f in products.items():
        with pytest.warns(pc.PyCausetDTypeWarning):
            f()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pc.dot(v64, v64), v64 @ m64  # same dtypes: no warning


def test_matmul_results_are_written_whole_over_reused_storage():
    # A float or complex product's result storage is no longer zeroed before BLAS (beta = 0
    # writes every element): over storage that held NaN, every shape (k = 0, a row, a column)
    # comes out NumPy's.
    rng = np.random.default_rng(5)
    for dtype in ("float32", "float64", "complex_float32", "complex_float64"):
        np_dt = to_np(pc.vector([0], dtype=dtype)).dtype
        for m, k, n in ((300, 300, 300), (300, 0, 300), (1, 300, 300), (300, 300, 1), (2, 1, 2)):
            junk = pc.matrix(np.full((300, 300), np.nan, dtype=np_dt))
            del junk  # its storage goes back to the pool
            a = rng.integers(-3, 4, (m, k)).astype(np_dt)
            b = rng.integers(-3, 4, (k, n)).astype(np_dt)
            got = to_np(pc.matrix(a) @ pc.matrix(b))
            np.testing.assert_array_equal(got, a @ b, err_msg=f"{dtype} {m}x{k}x{n}")


def test_a_1d_ndarray_times_a_matrix_warns_like_every_other_spelling():
    """`ndarray @ M` for a 1-D array called the engine's vector-matrix product directly, past the
    binding helper the other spellings share: a float32 array with a float64 matrix gave float32
    (the documented under-promotion) without the PyCausetDTypeWarning that says so."""
    m = np.arange(6.0).reshape(2, 3)
    v32 = np.array([1.0, 2.0], dtype=np.float32)
    M = pc.matrix(m)
    for spell in (lambda: v32 @ M, lambda: pc.vector(v32) @ M, lambda: pc.matmul(v32, M)):
        with pytest.warns(pc.PyCausetDTypeWarning, match="float32"):
            r = spell()
        assert r.dtype == "float32" and r.shape == (3,)
        np.testing.assert_allclose(np.asarray(r), v32 @ m, rtol=1e-6)
    B = pc.matrix(np.array([[True, False], [True, True]]))
    r = np.array([True, True]) @ B
    np.testing.assert_array_equal(np.asarray(r), [2, 1])
    with warnings.catch_warnings():  # same dtypes: nothing to say
        warnings.simplefilter("error")
        r = np.array([1.0, 2.0]) @ M
    np.testing.assert_array_equal(np.asarray(r), np.array([1.0, 2.0]) @ m)


def test_vector_dot_a_matrix():
    # v.dot(M) raised (it took vectors only); NumPy's ndarray.dot is v @ M.
    x = np.array([1.0, 2.0, 3.0])
    m = np.arange(9.0).reshape(3, 3)
    np.testing.assert_array_equal(to_np(pc.vector(x).dot(pc.matrix(m))), x.dot(m))


def test_matrix_product_of_a_matrix_times_inf_is_numpys():
    # The general product carries an operand's factor ((s A) @ B is computed as s (A @ B)); with
    # s = inf and a zero element of A, NumPy's product of the logical values is nan (0 * inf) and
    # the carried factor gives inf.
    a = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 0.0]])
    with np.errstate(invalid="ignore"):
        want = (a * np.inf) @ np.ones((3, 2))
    np.testing.assert_array_equal(to_np((pc.matrix(a) * np.inf) @ pc.matrix(np.ones((3, 2)))), want)


def test_dir_lists_the_native_names_reached_through_getattr():
    # dir(pc) listed only the module's globals: set_num_threads / get_num_threads (and
    # MatrixBase, VectorBase), reached through the module's
    # __getattr__, were missing although __all__ names them, so tab completion hid them.
    names = dir(pc)
    assert {"set_num_threads", "get_num_threads", "MatrixBase", "VectorBase"} <= set(names)
    assert set(pc.__all__) <= set(names)
    assert names == sorted(names)
    assert "_native" in names  # private globals stay listed, as for any module


def test_tester_l_and_k_argument_errors_and_messages():
    # astype(None) and get(2**64, 0) gave signature dumps, bool(empty) named the
    # wrong case, a datetime64 operand raised ValueError (every other unsupported dtype TypeError).
    v, M = pc.vector([1.5, 2.0]), pc.matrix([[1, 2], [3, 4]])
    assert v.astype(None).dtype == "float64"
    with pytest.raises(IndexError):
        M[2**64, 0]
    with pytest.raises(IndexError):
        v[-(2**70)]
    with pytest.raises(ValueError, match="empty"):
        bool(pc.vector(np.zeros(0)))
    with pytest.raises(ValueError, match="empty"):
        bool(pc.matrix(np.zeros((0, 2))))
    with pytest.raises(TypeError, match="Unsupported NumPy dtype"):
        M + np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[D]")


def test_export_to_a_numpy_only_dtype_is_numpys_astype():
    # Object / longdouble / string / datetime / structured targets raised "unsupported dtype".
    M = pc.matrix(np.arange(6.0).reshape(2, 3))
    A = np.asarray(M)
    for d in (object, np.longdouble, "U10", "S5", "datetime64[s]", [("a", "f8")]):
        r = np.asarray(M, dtype=d)
        assert r.dtype == np.dtype(d) and r.tolist() == A.astype(d).tolist()
    assert pc.to_numpy(M, dtype=object).dtype == object
    with pytest.raises(TypeError):
        np.asarray(M, dtype="nonsense")


def test_none_or_a_string_among_list_elements_is_refused_as_an_object_array():
    # NumPy holds [[None]] and [["a"]] in an object / str array, which PyCauset does not store:
    # TypeError, as for an object ndarray. None was read as nan.
    for bad in ([[None]], [[1, None]], [[1.5, "a"]]):
        with pytest.raises(TypeError, match="must be numbers"):
            pc.matrix(bad)
    with pytest.raises(TypeError, match="must be numbers"):
        pc.vector([None, 1])
    assert pc.matrix([[True, 2.5]]).dtype == "float64" and pc.matrix([[1, 2]]).dtype == "int32"


@pytest.mark.parametrize("axis", [0, -1])
def test_diff_of_order_zero_returns_the_operand_without_its_edges(axis):
    # Catalog 685: diff(a, n=0, prepend=p) joined p to a, where NumPy returns a as it is.
    a = np.array([[1.0, 2.0, 4.0], [7.0, 11.0, 16.0]])
    for kw in ({"prepend": 0}, {"append": [[5.0], [6.0]] if axis else [[5.0, 6.0, 7.0]]}, {"prepend": 0, "append": 9}):
        want = np.diff(a, n=0, axis=axis, **kw)
        np.testing.assert_array_equal(to_np(pc.diff(pc.matrix(a), n=0, axis=axis, **kw)), want)
    np.testing.assert_array_equal(to_np(pc.diff(pc.vector([1, 2, 3]), n=0, prepend=0)), [1, 2, 3])
    np.testing.assert_array_equal(to_np(pc.diff(pc.vector([1, 2, 3]), n=1, prepend=0)), [1, 1, 1])
    np.testing.assert_array_equal(to_np(pc.diff(pc.matrix(a), n=0, axis=5)), a)  # NumPy looks at no axis either
