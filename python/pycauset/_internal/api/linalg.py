"""Linear algebra: inv, solve, lstsq, solve_triangular, slogdet, determinant, cond, pinv, qr,
lu, svd, svdvals, cholesky, matrix_rank, matrix_power; the matrix functions expm, sqrtm, logm."""
from __future__ import annotations

from typing import Any

from .. import ops as _ops
from ..debug import debug as _debug
from ..debug import debug_time as _debug_time
from ..debug import enabled as _debug_enabled
from ..debug import matrix_desc as _matrix_desc


def inv(a: Any) -> Any:
    """The inverse of a square matrix (NumPy's `linalg.inv`). `invert` is element-wise NOT.

    NumPy's algorithm: LU with partial pivoting (the factorization of LAPACK `?getrf`, then
    triangular solves on A X = I).
    Every dtype, structure and view, in NumPy's LAPACK dtype: integers and bool in float64,
    float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
    in complex64, complex128 as is.
    Structure is kept: a triangular matrix (upper, or a lower view) inverts to a `TriangularMatrix`,
    a diagonal one to a `DiagonalMatrix`, an identity to `1/scale`, a symmetric, antisymmetric,
    Hermitian or skew-Hermitian one to its own class (the solve's rounding in the half that is not
    stored is dropped); a scaled view inverts with the reciprocal scale. The inverse is kept with
    the matrix (a derived value, while it is in RAM and at most 64 MB) until the matrix changes.

    Parameters
    ----------
    a : matrix or array-like
        Square.

    Returns
    -------
    matrix
        The inverse, in the LAPACK dtype.

    Raises
    ------
    numpy.linalg.LinAlgError
        Not square, or singular (a zero pivot; every strictly triangular matrix, such as a causal
        matrix).

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [4.0, 7.0], [2.0, 6.0] ])
    print(pc.inv(A))
    # [ [ 0.6 -0.7]
    #   [-0.2  0.4]]
    # the identity, to rounding
    print(pc.norm(pc.inv(A) @ A - pc.identity(2)) < 1e-12)  # True
    D = pc.inv(pc.diag([2.0, 4.0]))  # the inverse of a diagonal matrix stays diagonal
    print(type(D).__name__)  # DiagonalMatrix
    print(D)
    # [ [0.5  0.  ]
    #   [0.   0.25]]

    See Also
    --------
    solve : a linear system (cheaper than inv(a) @ b)
    pinv : the Moore-Penrose pseudoinverse
    det : the determinant
    matrix_power : an integer power by repeated squaring
    invert : element-wise NOT, not the inverse
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """
    if _debug_enabled():
        _debug(f"inv {_matrix_desc(a)}")
    with _debug_time("inv"):
        return _ops.inv(a)


def expm(a: Any) -> Any:
    """The matrix exponential e^A (SciPy's `scipy.linalg.expm`). `exp` is element-wise.

    SciPy's algorithm: Pade approximation with scaling and squaring (Al-Mohy & Higham 2009), its
    degree and the number of squarings chosen from norms of powers of A as SciPy chooses them.
    Every dtype, structure and view, in NumPy's LAPACK dtype (as SciPy): integers and bool in
    float64, float16 / float32 in float32, complex_float16 / complex_float32 in complex64,
    complex128 as is.
    Structure is kept: a diagonal matrix gives the diagonal of `exp` of its diagonal, an identity
    `s I` gives `e^s I`; a real symmetric or a Hermitian matrix gives `V diag(e^w) V^H` by `eigh`,
    of its own class; a triangular matrix gives a `TriangularMatrix` (a lower view a lower one),
    and a strictly triangular one, such as a causal matrix, the finite series `I + C + C^2 / 2! +
    ...` up to the first power that is zero (exact arithmetic would end it at the longest chain).

    Parameters
    ----------
    a : matrix or array-like
        Square.

    Returns
    -------
    matrix
        e^A, in the LAPACK dtype.

    Raises
    ------
    numpy.linalg.LinAlgError
        Not square.
    MemoryError
        The dense computation (about 9 n^2 values) does not fit the free RAM.

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [0.0, 1.0], [-1.0, 0.0] ])  # a rotation generator
    print(pc.expm(A))
    # [ [ 0.54030231  0.84147098]
    #   [-0.84147098  0.54030231]]
    C = pc.causal_matrix([ [0, 1, 1], [0, 0, 1], [0, 0, 0] ])
    E = pc.expm(C)  # I + C + C^2 / 2: a unit upper triangle
    print(type(E).__name__)  # TriangularMatrix
    print(E)
    # [ [1.  1.  1.5]
    #   [0.  1.  1. ]
    #   [0.  0.  1. ]]

    See Also
    --------
    logm : the matrix logarithm (its inverse)
    sqrtm : the principal square root
    exp : the element-wise exponential, not the matrix one
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """
    return _ops._ctx.native._expm(_ops._linalg_matrix(a))


def sqrtm(a: Any) -> Any:
    """The principal matrix square root X, X @ X = A (SciPy's `scipy.linalg.sqrtm`). `sqrt` is
    element-wise.

    SciPy's algorithm: a Schur form A = Z T Z^H (LAPACK `?gees`), the square root of T by the
    recursive blocked method of Deadman, Higham & Ralha (real 2 x 2 blocks by Higham's formula),
    then Z sqrt(T) Z^H. Every dtype, structure and view, in NumPy's LAPACK dtype (as SciPy). A real
    matrix has a real result unless an eigenvalue is a negative real number; then the result is
    complex (complex64 / complex128), the principal root.
    Structure is kept: a diagonal or identity matrix maps its diagonal (as `sqrt`, complex for a
    negative entry), a real symmetric or Hermitian matrix is `V diag(sqrt(w)) V^H` by `eigh` (its
    class; with a negative eigenvalue a real symmetric one gives a complex `SymmetricMatrix`, a
    Hermitian one a dense matrix), a triangular matrix gives a `TriangularMatrix`.
    A singular matrix (an eigenvalue exactly 0) or a perturbed Sylvester solve warns with
    `PyCausetLinAlgWarning`, as SciPy's `LinAlgWarning`: the root may then be inaccurate or not
    exist (a nonzero nilpotent matrix, such as a causal matrix, has none: inf appears).

    Parameters
    ----------
    a : matrix or array-like
        Square, finite.

    Returns
    -------
    matrix
        The principal square root.

    Raises
    ------
    numpy.linalg.LinAlgError
        Not square, or the Schur decomposition did not converge.
    ValueError
        `a` holds inf or nan (SciPy returns nan there).
    MemoryError
        The dense computation does not fit the free RAM.

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [1.0, 3.0], [1.0, 4.0] ])
    X = pc.sqrtm(A)
    print(X)
    # [ [0.75592895 1.13389342]
    #   [0.37796447 1.88982237]]
    print(pc.norm(X @ X - A) < 1e-12)  # True
    print(pc.sqrtm(pc.diag([4.0, -1.0])))  # a negative eigenvalue: complex
    # [ [2.+0.j 0.+0.j]
    #   [0.+0.j 0.+1.j]]

    See Also
    --------
    expm : the matrix exponential
    logm : the matrix logarithm
    sqrt : the element-wise square root, not the matrix one
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """
    value, singular, ill_conditioned = _ops._ctx.native._sqrtm(_ops._linalg_matrix(a))
    if singular or ill_conditioned:
        from ..warnings import PyCausetLinAlgWarning, warn

        warn("Matrix is singular. The result might be inaccurate or the array might not have a square root."
             if singular else
             "Matrix is ill-conditioned. The result might be inaccurate or the array might not have a square root.",
             PyCausetLinAlgWarning)
    return value


def logm(a: Any) -> Any:
    """The principal matrix logarithm L, expm(L) = A (SciPy's `scipy.linalg.logm`). `log` is
    element-wise.

    SciPy's algorithm: a Schur form A = Z T Z^H (LAPACK `?gees`, made complex), the logarithm of T
    by inverse scaling and squaring (Al-Mohy & Higham 2012: square roots of T until it is near I,
    then a Pade approximant in partial fractions, the diagonal and superdiagonal formed directly),
    then Z log(T) Z^H. Computed in double precision for every dtype, as SciPy: float64, or
    complex128 for complex input and for a real matrix with an eigenvalue that is a negative real
    number (the principal branch). A real matrix with no such eigenvalue has a real logarithm: the
    imaginary rounding of the complex computation is dropped (SciPy drops it when it is below a
    tolerance).
    Structure is kept: a diagonal or identity matrix maps its diagonal (as `log`), a real symmetric
    or Hermitian matrix is `V diag(log(w)) V^H` by `eigh` (its class, as for `sqrtm`), a triangular
    matrix gives a `TriangularMatrix`.
    Difference from SciPy: a singular matrix raises (SciPy replaces each zero of the triangular
    factor's diagonal by 1e-20, warns, and returns a finite result).

    Parameters
    ----------
    a : matrix or array-like
        Square, finite, nonsingular.

    Returns
    -------
    matrix
        The principal logarithm, float64 or complex128.

    Raises
    ------
    numpy.linalg.LinAlgError
        Not square, singular (an eigenvalue exactly 0; every strictly triangular matrix, such as a
        causal matrix), or the Schur decomposition did not converge.
    ValueError
        `a` holds inf or nan (as SciPy).
    MemoryError
        The dense computation does not fit the free RAM.

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [1.0, 3.0], [1.0, 4.0] ])
    L = pc.logm(A)
    print(L)
    # [ [-1.02571087  2.05142174]
    #   [ 0.68380725  1.02571087]]
    print(pc.norm(pc.expm(L) - A) < 1e-12)  # True

    See Also
    --------
    expm : the matrix exponential (its inverse)
    sqrtm : the principal square root
    log : the element-wise logarithm, not the matrix one
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """
    return _ops._ctx.native._logm(_ops._linalg_matrix(a))


def lstsq(a: Any, b: Any) -> Any:
    """The least-squares solution x minimizing `||a @ x - b||` (NumPy's `lstsq(a, b)[0]`).

    NumPy's algorithm: `?gelsd` with NumPy's default cutoff (singular values at or below
    `eps * max(m, n) * max(s)` count as zero), so a rank-deficient `a` gives the minimum-norm
    solution. Integers compute in float64, single precision stays single. Any shape, structure and
    view. Difference from NumPy: only x is returned (NumPy returns it with the residuals, the rank
    and the singular values).

    Parameters
    ----------
    a : matrix or array-like
        m x n.
    b : vector, matrix or array-like
        m rows.

    Returns
    -------
    vector or matrix
        x (n rows), of `b`'s kind.

    Examples
    --------
    import pycauset as pc

    # fit y = c0 + c1 t through (0, 1), (1, 2), (2, 2)
    A = pc.matrix([ [1.0, 0.0], [1.0, 1.0], [1.0, 2.0] ])
    y = pc.vector([1.0, 2.0, 2.0])
    # the intercept and the slope
    print(pc.lstsq(A, y))  # [1.16666667 0.5       ]

    See Also
    --------
    solve : the solution of a @ x = b
    pinv : the Moore-Penrose pseudoinverse
    qr : the QR decomposition
    svd : the singular value decomposition
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """
    return _ops.lstsq(a, b)


def slogdet(a: Any) -> tuple[float, float]:
    """The sign and log of the absolute determinant (NumPy's `linalg.slogdet`), from the LU pivots.

    It does not overflow where `determinant` would. Every dtype, structure and view, in NumPy's
    LAPACK dtype: integers and bool in float64,
    float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
    in complex64, complex128 as is.

    Parameters
    ----------
    a : matrix or array-like
        Square.

    Returns
    -------
    tuple
        `(sign, logabsdet)`: `sign` is -1.0, 0.0 or 1.0 for real matrices, a complex number of
        modulus 1 for complex ones; `logabsdet` is `log(abs(det(a)))`, `-inf` when singular.

    Raises
    ------
    numpy.linalg.LinAlgError
        Not square.

    Examples
    --------
    import pycauset as pc

    sign, logdet = pc.slogdet(pc.matrix([ [1.0, 2.0], [3.0, 4.0] ]))
    # det = -2: sign -1, log 2
    print(sign, logdet)  # -1.0 0.6931471805599455
    big = pc.diag([10.0] * 400)      # det = 10^400 overflows a float
    print(pc.det(big), pc.slogdet(big))  # inf (1.0, 921.0340371976151)

    See Also
    --------
    det : the determinant
    lu : the LU decomposition with pivoting
    """
    return _ops.slogdet(a)


def cond(a: Any, p: Any = None) -> float:
    """The condition number (NumPy's `linalg.cond`).

    Parameters
    ----------
    a : matrix or array-like
        The matrix (square unless p is None or 2 / -2).
    p : None, int, float or str
        `None` or `2`: the largest over the smallest singular value; `-2` the inverse ratio; `1`,
        `-1`, `inf`, `-inf`, `'fro'`, `'nuc'`: `norm(a, p) * norm(inv(a), p)`.

    Returns
    -------
    float
        `inf` for a singular matrix, as NumPy.

    Raises
    ------
    numpy.linalg.LinAlgError
        An inf or nan element with p None / 2 / -2 ("SVD did not converge", as every SVD-based
        function: NumPy's result there depends on the platform); `p` other than None / 2 / -2
        on a non-square matrix.
    ValueError
        A `p` NumPy does not define (`3`).

    Examples
    --------
    import pycauset as pc

    print(pc.cond(pc.matrix([ [2.0, 0.0], [0.0, 1.0] ])))  # 2.0
    # nearly singular: large
    print(pc.cond(pc.matrix([ [1.0, 1.0], [1.0, 1.0001] ])))  # 40002.00007491187

    See Also
    --------
    norm : vector and matrix norms
    svdvals : the singular values only
    matrix_rank : the numerical rank
    inv : the matrix inverse
    """
    return _ops.cond(a, p=p)


def solve_triangular(a: Any, b: Any) -> Any:
    """The solution X of `a @ X = b` for a triangular, diagonal or identity `a`: one triangular solve.

    `a` is a `TriangularMatrix` (or a view of one, such as its transpose), a `DiagonalMatrix` or an
    `IdentityMatrix`. The answer is `solve(a, b)`'s, which recognises the structure too: O(n^2) per
    right-hand side (`?trsm`), in NumPy's LAPACK dtype.

    Parameters
    ----------
    a : TriangularMatrix, DiagonalMatrix or IdentityMatrix
        The triangle.
    b : vector or matrix
        The right-hand side.

    Returns
    -------
    vector or matrix
        X, of `b`'s kind.

    Raises
    ------
    ValueError
        Another class of `a` (use `solve`).
    numpy.linalg.LinAlgError
        A zero on the diagonal (every strictly triangular matrix).

    Examples
    --------
    import pycauset as pc

    A = pc.TriangularMatrix(3, dtype="float64", has_diagonal=True)
    A[0, 0], A[1, 1], A[2, 2], A[0, 2] = 1.0, 2.0, 4.0, 1.0
    x = pc.solve_triangular(A, pc.vector([1.0, 2.0, 3.0]))
    assert abs(x[2] - 0.75) < 1e-15

    See Also
    --------
    solve : the solution of a @ x = b
    inv : the matrix inverse
    lu : the LU decomposition with pivoting
    cholesky : the Cholesky factor
    """
    return _ops.solve_triangular(a, b)


def pinv(a: Any) -> Any:
    """The Moore-Penrose pseudoinverse (NumPy's `linalg.pinv(a, rtol=None)`).

    `A = U S V^H` gives `A+ = V S+ U^H`, singular values at or below `max(m, n) * eps * max(s)`
    counting as zero (eps of the dtype computed in). That is NumPy's cutoff with `rtol=None`, not
    its default: NumPy 2.4's default is `rcond=1e-15` whatever the dtype, which keeps round-off
    singular values of single-precision input (a rank-2 float32 6 x 6 matrix: entries up to 6e8
    in NumPy's default pseudoinverse, up to 0.4 here and with `rtol=None`).
    Every dtype, structure and view, in NumPy's LAPACK dtype: integers and bool in float64,
    float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
    in complex64, complex128 as
    is. Through `svd` and the engine's matmul; a `DiagonalMatrix` or `IdentityMatrix` from its
    diagonal (1 / d above the cutoff, else 0), in O(n).

    Parameters
    ----------
    a : matrix or array-like
        m x n.

    Returns
    -------
    DenseMatrix or DiagonalMatrix
        n x m, in the LAPACK dtype; a `DiagonalMatrix` for a diagonal or identity `a`.

    Raises
    ------
    numpy.linalg.LinAlgError
        An infinite or nan element ("SVD did not converge").

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [1.0, 0.0], [0.0, 0.0] ])   # singular: inv would raise
    print(pc.pinv(A))
    # [ [1. 0.]
    #   [0. 0.]]

    See Also
    --------
    inv : the matrix inverse
    lstsq : the least-squares solution
    svd : the singular value decomposition
    matrix_rank : the numerical rank
    """
    return _ops.pinv(a)


def cholesky(a: Any) -> Any:
    """The Cholesky factor L, `L @ L.H = a`, of a symmetric / Hermitian positive-definite matrix.

    As NumPy's `linalg.cholesky`: only the lower triangle is read; L is a lower `TriangularMatrix`
    (a transposed view of an upper triangle), in the LAPACK dtype.
    Every dtype, structure and view, in NumPy's LAPACK dtype: integers and bool in float64,
    float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
    in complex64, complex128 as is. LAPACK `?potrf`.

    Parameters
    ----------
    a : matrix or array-like
        Square.

    Returns
    -------
    TriangularMatrix
        L, lower triangular.

    Raises
    ------
    numpy.linalg.LinAlgError
        Not positive definite, or not square.

    Examples
    --------
    import pycauset as pc

    A = pc.symmetric([ [4.0, 2.0], [2.0, 3.0] ])
    L = pc.cholesky(A)
    print(L)                         # lower triangular
    # [ [2.         0.        ]
    #   [1.         1.41421356]]
    print(L @ L.T)                   # A again
    # [ [4. 2.]
    #   [2. 3.]]

    See Also
    --------
    lu : the LU decomposition with pivoting
    eigh : eigenpairs of a symmetric or Hermitian matrix
    solve : the solution of a @ x = b
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """
    return _ops.cholesky(a)


def qr(a: Any, mode: str = 'reduced') -> Any:
    """The QR decomposition `a = Q R` (NumPy's `linalg.qr`).

    NumPy's routine on NumPy's layout (`?geqrf` + `?orgqr` / `?ungqr` on a column-major copy), so
    Q and R are NumPy's, signs included, also past a pivot that is 0 to rounding (where the sign
    of the next reflector follows the sign of a zero). R's diagonal is real. A `DiagonalMatrix`
    or `IdentityMatrix` is answered from its diagonal (LAPACK's reflectors of it: Q the identity
    for real pivots), Q and R in its class.
    Every dtype, structure and view, in NumPy's LAPACK dtype:
    integers and bool in float64,
    float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
    in complex64, complex128 as is.

    Parameters
    ----------
    a : matrix or array-like
        Any shape (m x n; k = min(m, n)).
    mode : str
        `'reduced'`: Q m x k, R k x n; `'complete'`: Q m x m, R m x n; `'r'`: R only. NumPy's
        `'raw'` is not offered.

    Returns
    -------
    tuple or matrix
        `(Q, R)`, or R for `mode='r'`; a square R is a `TriangularMatrix`.

    Raises
    ------
    ValueError
        Another mode.

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
    Q, R = pc.qr(A)
    print(R)                         # upper triangular
    # [ [-3.16227766 -4.42718872]
    #   [ 0.         -0.63245553]]
    # Q has orthonormal columns
    print(pc.norm(Q.T @ Q - pc.identity(2)) < 1e-12)  # True

    See Also
    --------
    lu : the LU decomposition with pivoting
    lstsq : the least-squares solution
    svd : the singular value decomposition
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """
    return _ops.qr(a, mode=mode)


def svd(a: Any, full_matrices: bool = True, compute_uv: bool = True, *, k: Any = None, m: Any = None,
        tol: Any = None) -> Any:
    """The singular value decomposition `a = U @ diag(S) @ Vh` (NumPy's `linalg.svd`): `?gesdd`.

    Any shape. Every dtype, structure and view, in NumPy's LAPACK dtype: integers and bool in float64,
    float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
    in complex64, complex128 as is. LAPACK runs on NumPy's layout (a column-major copy): in double
    precision U and Vh are NumPy's, signs included (bit for bit with the same LAPACK build); in
    single precision they follow the engine's LAPACK build, which can differ from NumPy's in the
    last digits and in a vector's sign.

    **The k largest (`k`)** are SciPy's `svds`: the leading k triplets of a real matrix
    (U m x k, S k descending, Vh k x n, in float64), through block products with `a` and `a.T`
    only. The matrix is never copied, so it can be file-backed, a lazy expression or a causal
    matrix of 10^5 or more elements. The solver is block Krylov-Schur on a.T @ a (a @ a.T when
    a is wide; never formed: a product with `a` then one with `a.T`), whose eigenvalues are
    S**2, as SciPy's ARPACK route. Values below about 1e-4 of the largest lose a few digits
    to the squaring (the dense SVD does not). Its convergence is the top-k
    `eigh`'s, which checks each value's residual with a fresh product. Where the dense SVD is
    faster (min(m, n) <= 64, or k from min(m, n) / 40 for values, / 15 with vectors) it is the dense SVD's leading k, with
    the same results to rounding. `full_matrices` does not apply. A complex matrix with k raises
    TypeError.

    Parameters
    ----------
    a : matrix or array-like
        m x n.
    full_matrices : bool
        U m x m and Vh n x n (True), or m x k and k x n (k = min(m, n)).
    compute_uv : bool
        False returns S only (as `svdvals`).
    k : int, optional
        Only the k largest singular values (and their vectors), 1 <= k <= min(m, n).
    m : int, optional
        With k: the solver's subspace size (the default from k).
    tol : float, optional
        With k: the residual tolerance, relative to each value (default 1e-6).

    Returns
    -------
    tuple or DenseVector
        `(U, S, Vh)`, S the k singular values descending (real, also for complex input); or S.

    Raises
    ------
    numpy.linalg.LinAlgError
        A matrix with an infinite or nan element raises `numpy.linalg.LinAlgError("SVD did not
        converge")` on every platform (LAPACK's SVD is undefined there; NumPy's answer depends on the
        platform's LAPACK).

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [3.0, 0.0], [4.0, 5.0] ])
    U, S, Vh = pc.svd(A)
    # descending
    print(S)  # [6.70820393 2.23606798]
    # A again, to rounding
    print(pc.norm(U @ pc.diag(S) @ Vh - A) < 1e-12)  # True

    See Also
    --------
    svdvals : the singular values only
    pinv : the Moore-Penrose pseudoinverse
    matrix_rank : the numerical rank
    eigh : eigenpairs of a symmetric or Hermitian matrix
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """
    return _ops.svd(a, full_matrices=full_matrices, compute_uv=compute_uv, k=k, m=m, tol=tol)


def lu(a: Any) -> Any:
    """The LU decomposition with partial pivoting, `a = L[p] @ U` (SciPy's `linalg.lu` with
    `p_indices=True`; NumPy has none).

    A singular matrix still factors (U has a zero on its diagonal). Every dtype, structure and
    view, in NumPy's LAPACK dtype: integers and bool in float64,
    float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
    in complex64, complex128 as is.
    The factorization of LAPACK `?getrf` (a recursive LU on OpenBLAS products).

    Parameters
    ----------
    a : matrix or array-like
        m x n (k = min(m, n)).

    Returns
    -------
    tuple
        `(p, L, U)`: p the permutation as m row indices (an int64 vector: row i of `a` is row
        `p[i]` of `L @ U`), L m x k unit lower triangular, U k x n upper triangular; a square L
        or U is a `TriangularMatrix`.

    Notes
    -----
    The permutation is returned as indices, not as SciPy's default dense m x m matrix `P`
    (`P[i, p[i]] = 1`): that matrix holds m^2 numbers for m pieces of information (1.15 GB at
    m = 12,000).

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
    p, L, U = pc.lu(A)
    print(p)                         # the rows were swapped (partial pivoting)
    # [1 0]
    print(L)
    # [ [1.         0.        ]
    #   [0.33333333 1.        ]]
    print(U)
    # [ [3.         4.        ]
    #   [0.         0.66666667]]
    print((L @ U)[p])                # A again
    # [ [1. 2.]
    #   [3. 4.]]

    See Also
    --------
    solve : the solution of a @ x = b
    det : the determinant
    slogdet : sign and log of the determinant (no overflow)
    qr : the QR decomposition
    cholesky : the Cholesky factor
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """
    return _ops.lu(a)


def lu_factor(a: Any) -> Any:
    """The LU factorization of `a` in compact form, `(lu, piv)` (SciPy's `linalg.lu_factor`).

    `lu` holds L strictly below the diagonal (its unit diagonal is implied) and U on and above
    it; `piv` the row interchanges (0-based: row i was interchanged with row `piv[i]`). Pass the
    pair to `lu_solve` to solve with the same matrix again at O(n²) a right-hand side instead
    of O(n³). The factorization is remembered with `a`, so `solve`, `det`, `slogdet`, `inv` and
    `lu` of the same matrix factor it only once (while it is in RAM and at most 64 MB).
    A singular matrix still factors (U has a zero on its diagonal). Every dtype, structure and
    view, in NumPy's LAPACK dtype: integers and bool in float64, float16 / float32 in float32,
    complex_float16 / complex_float32 in complex64, complex128 as is.

    Parameters
    ----------
    a : matrix or array-like
        m x n.

    Returns
    -------
    tuple
        `(lu, piv)`: `lu` an m x n matrix, `piv` an int32 vector of length min(m, n).

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
    lu, piv = pc.lu_factor(A)
    print(piv)                       # row 0 was interchanged with row 1
    # [1 1]
    print(pc.lu_solve((lu, piv), pc.vector([5.0, 6.0])))
    # [-4.   4.5]

    See Also
    --------
    lu_solve : solve with the factorization
    lu : the factorization as p, L, U
    solve : the solution of a @ x = b
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """
    return _ops.lu_factor(a)


def lu_solve(lu_and_piv: Any, b: Any, trans: Any = 0) -> Any:
    """The solution x of `a @ x = b` from `lu_factor(a)` (SciPy's `linalg.lu_solve`).

    Two triangular solves and the row interchanges: O(n²) for each column of `b`, with no
    factorization. `trans` picks the system: 0 solves `a @ x = b`, 1 `a.T @ x = b`, 2
    `a.H @ x = b`. A zero on U's diagonal (a singular `a`) gives inf
    or nan, as SciPy's; `solve` raises instead.

    Parameters
    ----------
    lu_and_piv : tuple
        `(lu, piv)` from `lu_factor`.
    b : vector, matrix or array-like
        The right-hand side (its rows = `lu`'s).
    trans : {0, 1, 2}
        Which system to solve.

    Returns
    -------
    vector or matrix
        x, of `b`'s kind, in the common LAPACK dtype of `lu` and `b`.

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [4.0, 1.0], [2.0, 3.0] ])
    f = pc.lu_factor(A)
    print(pc.lu_solve(f, pc.vector([1.0, 2.0])))           # as pc.solve(A, b)
    # [0.1 0.6]
    print(pc.lu_solve(f, pc.vector([1.0, 2.0]), trans=1))  # A.T @ x = b
    # [-0.1  0.7]

    See Also
    --------
    lu_factor : the factorization
    solve : factor and solve in one call
    cho_solve : the same with a Cholesky factor
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """
    return _ops.lu_solve(lu_and_piv, b, trans)


def cho_factor(a: Any, lower: bool = False) -> Any:
    """The Cholesky factorization of a Hermitian positive-definite `a`, `(c, lower)` (SciPy's
    `linalg.cho_factor`).

    `c` is the lower factor L, `a = L @ L.H`, when `lower` is true, else the upper factor
    U = L.H, `a = U.H @ U` (SciPy's default). It is a `TriangularMatrix`: the other triangle is
    0 (in SciPy's array it is left unspecified). Pass the pair to `cho_solve`. Only the lower
    triangle of `a` is read, as `cholesky`. The factor is remembered with `a` (as `cholesky`'s).

    Parameters
    ----------
    a : matrix or array-like
        Square, Hermitian positive definite.
    lower : bool
        Return L (true) or U (false, the default).

    Returns
    -------
    tuple
        `(c, lower)`.

    Raises
    ------
    numpy.linalg.LinAlgError
        Not positive definite, or not square.

    Examples
    --------
    import pycauset as pc

    A = pc.symmetric([ [4.0, 2.0], [2.0, 3.0] ])
    c, lower = pc.cho_factor(A)
    print(c)                         # U, upper triangular
    # [ [2.         1.        ]
    #   [0.         1.41421356]]
    print(pc.cho_solve((c, lower), pc.vector([2.0, 1.0])))
    # [0.5 0. ]

    See Also
    --------
    cho_solve : solve with the factorization
    cholesky : the lower factor alone (NumPy's)
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """
    return _ops.cho_factor(a, lower)


def cho_solve(c_and_lower: Any, b: Any) -> Any:
    """The solution x of `a @ x = b` from `cho_factor(a)` (SciPy's `linalg.cho_solve`).

    Two triangular solves, O(n²) for each column of `b`. Only the triangle of `c` that
    `lower` names is read, so a full matrix with the factor in that triangle works too.

    Parameters
    ----------
    c_and_lower : tuple
        `(c, lower)` from `cho_factor`.
    b : vector, matrix or array-like
        The right-hand side (its rows = `c`'s).

    Returns
    -------
    vector or matrix
        x, of `b`'s kind, in the common LAPACK dtype of `c` and `b`.

    Examples
    --------
    import pycauset as pc

    A = pc.symmetric([ [4.0, 2.0], [2.0, 3.0] ])
    print(pc.cho_solve(pc.cho_factor(A), pc.vector([6.0, 5.0])))
    # [1. 1.]

    See Also
    --------
    cho_factor : the factorization
    lu_solve : the same with an LU factor
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """
    return _ops.cho_solve(c_and_lower, b)


def solve(a: Any, b: Any) -> Any:
    """The solution X of `a @ X = b` (NumPy's `linalg.solve`).

    NumPy's algorithm: LU with partial pivoting (the factorization of LAPACK `?getrf`, then
    triangular solves) in the operands'
    common LAPACK dtype. The factorization is `lu_factor(a)`'s and is remembered with `a`
    (in RAM, up to 64 MB), so a second solve with the same matrix costs O(n²); for larger
    matrices keep `lu_factor(a)` and call `lu_solve`. A triangular or diagonal `a` is one
    triangular solve. Every dtype, structure and view, in NumPy's LAPACK dtype: integers and bool in float64,
    float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
    in complex64, complex128 as is.

    Parameters
    ----------
    a : matrix or array-like
        Square.
    b : vector, matrix or array-like
        The right-hand side (its rows = `a`'s).

    Returns
    -------
    vector or matrix
        X, of `b`'s kind.

    Raises
    ------
    numpy.linalg.LinAlgError
        `a` is not square or is singular. (An inf or nan in `a` or `b` is not an error: it
        spreads through the elimination, and which elements of the result it reaches can
        differ from NumPy's, whose kernels skip different zero products.)
    ValueError
        `b`'s rows differ from `a`'s.

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [4.0, 1.0], [2.0, 3.0] ])
    b = pc.vector([1.0, 2.0])
    x = pc.solve(A, b)
    print(x)  # [0.1 0.6]
    # b again
    print(A @ x)  # [1. 2.]
    B = pc.matrix([ [1.0, 0.0], [0.0, 1.0] ])
    print(pc.solve(A, B))            # several right-hand sides: here the inverse
    # [ [ 0.3 -0.1]
    #   [-0.2  0.4]]

    See Also
    --------
    solve_triangular : one triangular solve
    lstsq : the least-squares solution
    inv : the inverse (solve is cheaper than inv(a) @ b)
    lu : the LU decomposition with pivoting
    cholesky : the Cholesky factor
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """
    if _debug_enabled():
        _debug(f"solve {_matrix_desc(a)} with RHS {_matrix_desc(b)}")
    with _debug_time("solve"):
        return _ops.solve(a, b)


def determinant(a: Any) -> Any:
    """The determinant of a square matrix (NumPy's `linalg.det`; `det` and `determinant` are two names for it).

    LU in the LAPACK dtype; structured classes use their structure (a triangular matrix multiplies
    its diagonal). Every dtype, structure and view, in NumPy's LAPACK dtype: integers and bool in float64,
    float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
    in complex64, complex128 as is.

    Parameters
    ----------
    a : matrix or array-like
        Square.

    Returns
    -------
    float or complex
        `complex` for complex matrices, `float` otherwise.

    Raises
    ------
    numpy.linalg.LinAlgError
        Not square.

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [4.0, 1.0], [2.0, 3.0] ])
    # det and determinant are one function
    print(pc.det(A))  # 10.0
    # a diagonal matrix: the product of the diagonal
    print(pc.det(pc.diag([2.0, 3.0, 4.0])))  # 24.0
    # integer input gives a float, as in NumPy
    print(pc.det(pc.matrix([ [1, 2], [3, 4] ])))  # -2.0

    See Also
    --------
    slogdet : sign and log of the determinant (no overflow)
    lu : the LU decomposition with pivoting
    inv : the matrix inverse
    trace : the sum of the diagonal
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """
    return _ops.determinant(a)


def svdvals(a: Any, *, k: Any = None, m: Any = None, tol: Any = None) -> Any:
    """The singular values of a matrix, descending (the S of `svd`, without U and Vh).

    With `k`, only the k largest of a real matrix, through block products with `a` and `a.T`
    (as `svd` with k: SciPy's `svds(a, k, return_singular_vectors=False)`), in float64.

    Parameters
    ----------
    a : matrix or array-like
        Any shape.
    k : int, optional
        Only the k largest, 1 <= k <= min(m, n).
    m : int, optional
        With k: the solver's subspace size.
    tol : float, optional
        With k: the residual tolerance (default 1e-6).

    Returns
    -------
    DenseVector
        Real, descending.

    Raises
    ------
    numpy.linalg.LinAlgError
        An infinite or nan element ("SVD did not converge").

    Examples
    --------
    import pycauset as pc

    assert list(pc.svdvals(pc.matrix([ [1.0, 0.0], [0.0, 2.0] ]))) == [2.0, 1.0]

    See Also
    --------
    svd : the singular value decomposition
    norm : vector and matrix norms
    cond : the condition number
    matrix_rank : the numerical rank
    """
    return _ops.svdvals(a, k=k, m=m, tol=tol)


def matrix_rank(a: Any, tol: Any = None) -> int:
    """The numerical rank: the number of singular values above `tol` (NumPy's `linalg.matrix_rank`).

    `matrix_rank` and `rank` are two names for it. Every dtype, structure and view.

    Parameters
    ----------
    a : matrix, vector or array-like
        Any shape; a vector (1-D) has rank 1 unless every element is zero, as NumPy.
    tol : float or None
        The threshold; `None` is NumPy's, `max(s) * max(m, n) * eps`.

    Returns
    -------
    int
        The rank.

    Raises
    ------
    numpy.linalg.LinAlgError
        An infinite or nan element ("SVD did not converge").

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [1.0, 2.0], [2.0, 4.0] ])   # the second row is twice the first
    print(pc.matrix_rank(A))  # 1
    # rank is another name for it
    print(pc.rank(pc.identity(5)))  # 5

    See Also
    --------
    svdvals : the singular values only
    pinv : the Moore-Penrose pseudoinverse
    cond : the condition number
    svd : the singular value decomposition
    """
    return _ops.matrix_rank(a, tol=tol)


def matrix_power(a: Any, n: int) -> Any:
    """The integer power `a^n` of a square matrix (NumPy's `linalg.matrix_power`), by repeated squaring.

    `n == 0` gives the identity of `a`'s shape and dtype, `n == 1` `a` itself (as NumPy), `n < 0`
    the power of the inverse. A float or complex power is a tree of lazy products, so
    `matrix_power(A, k) @ x` is k matrix-vector products.

    Parameters
    ----------
    a : matrix
        Square.
    n : int
        The exponent.

    Returns
    -------
    matrix
        `a^n` (integer powers are exact: the dtype widens instead of wrapping).

    Raises
    ------
    TypeError
        `n` is not an integer (NumPy's message, "exponent must be an integer").
    numpy.linalg.LinAlgError
        Non-square `a`, or `n < 0` with a singular `a`.
    OverflowError
        An integer entry of `a^n` does not fit int64 (uint64 for an unsigned `a`, and for a
        non-negative `a` such as a causal matrix, whose powers are non-negative: such a result
        passing int64 is uint64, as Value Bounds says). For an `a` with negative entries, also an
        entry of an intermediate power that does not fit.

    Notes
    -----
    Integer powers are squared through matmul, whose products are exact (DType System §5.1).
    When an intermediate square of a non-negative integer or bool `a` (a causal matrix) passes
    64 bits, the power is computed again with every intermediate power capped at 64 bits, so
    the result is exact wherever it fits, even when an intermediate power does not: `C^68` of a
    70-element chain is at most 68 although `C^32` passes 2^64. Its dtype is then the smallest
    integer dtype that holds the result's values (no narrower than NumPy's matmul dtype); the
    result is dense, or a `TriangularMatrix` for an upper triangular `a`. That route is 2-3x
    slower than squaring, so it runs only when squaring overflows.

    Examples
    --------
    import numpy as np
    import pycauset as pc
    from pycauset import synthetic

    A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
    expected = np.linalg.matrix_power(np.asarray(A), 3)
    np.testing.assert_allclose(np.asarray(pc.matrix_power(A, 3)), expected)
    C = synthetic.chain(70).C                    # a 70-element chain: C^32 passes 2^64
    assert pc.matrix_power(C, 68).max() == 68    # the paths of 68 steps

    See Also
    --------
    matmul : the matrix product
    inv : the matrix inverse
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """
    return _ops.matrix_power(a, n)
