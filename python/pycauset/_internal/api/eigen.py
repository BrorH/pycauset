"""Eigenvalues: eigh, eigvalsh, eig, eigvals, eigvals_arnoldi, eigvals_skew, eig_skew."""
from __future__ import annotations

from typing import Any

from .. import ops as _ops


def eigh(
    a: Any, *, k: int | None = None, m: int | None = None, tol: float | None = None, dtype: Any = None
) -> tuple[Any, Any]:
    """The eigenvalues and eigenvectors of a real symmetric or complex Hermitian matrix (NumPy's `linalg.eigh`).

    Only the lower triangle is read (NumPy's default `UPLO='L'`). Every dtype, structure and
    view, in NumPy's LAPACK dtype: integers and bool in float64,
    float16 (which NumPy's linalg refuses) / float32 in float32, complex64
    in complex64, complex128 as is. LAPACK `?syevd` /
    `?heevd` on NumPy's layout (a column-major copy, UPLO='L'): in double precision the
    eigenvectors are NumPy's, signs included (bit for bit with the same LAPACK build); in single
    precision they follow the engine's LAPACK build, which can differ from NumPy's in the last
    digits and in a vector's sign. The result is kept with the matrix
    (a derived value) until it changes.

    **Top-k (`k`).** `pc.eigh(a, k=10)` returns only the 10 eigenpairs of largest magnitude, by
    a block Krylov solver that reads `a` through matrix-vector products only: `a` is never
    copied, so it can be larger than RAM (a file-backed matrix, or the lazy Pauli-Jordan
    operator `pc.pauli_jordan(c)` over the causal bits). Its memory, besides the matrix's own storage, is the
    Krylov basis (2m vectors of length n: m = max(64, 2k + 16) for the causal closures from
    32,768 elements, max(30, 2k + 2) otherwise), the solver's other working vectors, the n x k
    result, and for a file-backed matrix the read buffers of the passes (up to a quarter of the
    free memory). For the Pauli-Jordan matrix with k = 10 that is about 300 vectors of length n
    (470 MB measured at n = 200,000; about 2.4 GB at n = 10^6) plus the buffers.
    Order: descending magnitude, ties (magnitudes equal to rounding) positive first.
    This is not the full spectrum's order (ascending, as NumPy's): `w[-1]` is the largest
    eigenvalue without `k` and the k-th largest in magnitude with it, so read `w[0]` for the
    largest in magnitude of a top-k result, or sort it. For the Pauli-Jordan matrix, whose
    eigenvalues come in pairs ±λ, an odd `k` returns one member of the last pair only: ask
    for an even `k` to get whole pairs. Accepted: a real matrix that is exactly symmetric, the
    Pauli-Jordan matrix iD = i times a real antisymmetric one (complex eigenvectors), and complex
    matrices whose values are all real or all imaginary with that structure (read once into a real copy). The
    values are float64, the vectors float64 (real input) or complex128 (iD). An eigenvector's
    error is about its residual divided by the gap to the nearest other eigenvalue; within a
    repeated eigenvalue any orthonormal basis of its eigenspace is returned. Without `k` the
    whole matrix must fit in RAM with LAPACK's workspace: n = 40,000 complex (iD) is 26 GB, and
    the solve peaks at about 2.2 times that for the values and 3 times with vectors; a call that
    cannot fit in the free RAM is refused up front (MemoryError, pointing to `k`). Where k is
    large for n the dense solve is faster and is taken, up to n = 8192: with vectors from about
    max(20, n / 90) for a stored matrix and n^2 / 12,500 for a causal closure, values only
    (`eigvalsh`) from max(8, n / 115) and n / 35. Its values agree with the other function's to
    rounding (bit for bit otherwise).

    **Repeated eigenvalues.** A Krylov solver sees as many copies of an eigenvalue as it has
    start vectors: the top-k solver starts from blocks of 4, and when a converged value shows
    4 copies (or 8, ...) it adds 4 fresh random directions and goes on, so every copy among the
    k largest comes back (for iD of `synthetic.product_order([12, 12, 12])`, k = 6: 266.72,
    -266.72, 96.04, 96.04, -96.04, -96.04, as NumPy; 5 to 12 copies of one value, and ten
    values within 1e-9 of each other, all found). Each probe costs about the passes of the first solve again.
    The residual bound holds relative to `|w|`; for an eigenvalue near 0 the residual is at
    rounding level of the largest one instead.

    Parameters
    ----------
    a : matrix or array-like
        Square.
    k : int or None
        None (the default): every eigenvalue, by the dense solver above. An integer: only the
        `k` of largest magnitude, by the top-k solver (see "Top-k" above).
    m : int or None
        With `k`: the Krylov subspace size (None: the solver's default, at least 2k). A larger
        `m` can converge in fewer passes and needs more memory.
    tol : float or None
        With `k`: the residual tolerance, in (0, 1) (None: 1e-6 for values alone and in single precision,
        1e-8 with vectors: "Dtypes and precision" in Linear Algebra Operations): every returned pair has
        ||a x - w x|| <= tol * |w| for its unit vector x, checked with a fresh product (below
        rounding level, about 64 eps sqrt(n) of the largest |w|, that level instead).
    dtype : dtype or None
        The working dtype (None: `a`'s own; float32 input is solved in float32, never promoted
        silently). `dtype="float64"` (complex128 for complex input: a real dtype for complex input
        raises TypeError, as it would drop the imaginary parts) solves in double precision,
        reading `a` as `a.astype(dtype)` does: one converted copy, made where the solver first
        reads it (in RAM, or a file past the memory limit, by the copy's own plan). With `k`
        and no `tol`, single-precision input (float16, float32, complex64) gives a
        `PyCausetWarning` (once per call site) that names this flag; a `tol` of your own, or the
        whole spectrum, gives none.

    Returns
    -------
    tuple
        `(w, v)`: `w` the real eigenvalues, ascending (float32 or float64); `v` a matrix whose
        columns are the orthonormal eigenvectors, in the LAPACK dtype. With `k`: `w` the k
        values by descending magnitude, `v` n x k.

    Raises
    ------
    numpy.linalg.LinAlgError
        Not square.
    ValueError
        With `k`: k not in 1..n, m < 1, tol not in (0, 1), or a matrix that is not exactly
        symmetric (the top-k solver reads both triangles).
    TypeError
        `m` or `tol` without `k`; with `k`: k or m not an integer, or a complex matrix whose
        values are neither all real nor all imaginary.
    RuntimeError
        With `k`: an inf or nan in the matrix (a product is not finite), or no convergence to
        `tol` (the message says which remedy: a larger m or tol, or a scaled matrix).

    Examples
    --------
    import pycauset as pc

    S = pc.symmetric([ [2.0, 1.0], [1.0, 2.0] ])
    w, v = pc.eigh(S)
    # ascending, as NumPy
    print(w)  # [1. 3.]
    print(v)                         # the eigenvectors are the columns
    # [ [-0.70710678  0.70710678]
    #   [ 0.70710678  0.70710678]]
    iD = pc.pauli_jordan(pc.spacetime.MinkowskiDiamond(2).sprinkle(2000, seed=1))
    w, v = pc.eigh(iD, k=4)          # the 4 eigenvalues of largest magnitude, and their vectors
    print(w.shape, v.shape)  # (4,) (2000, 4)

    See Also
    --------
    eigvalsh : eigenvalues of a symmetric or Hermitian matrix
    eig : eigenpairs of a general matrix
    eig_skew : the k largest eigenpairs of a skew-symmetric matrix
    svd : the singular value decomposition
    pauli_jordan : the Pauli-Jordan matrix of a causal set
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """
    return _ops.eigh(a, k, m, tol, dtype)


def eigvalsh(a: Any, *, k: int | None = None, m: int | None = None, tol: float | None = None, dtype: Any = None) -> Any:
    """The eigenvalues of a real symmetric or complex Hermitian matrix (NumPy's `linalg.eigvalsh`).

    Only the lower triangle is read (NumPy's default `UPLO='L'`). Every dtype, structure and
    view, in NumPy's LAPACK dtype: integers and bool in float64,
    float16 (which NumPy's linalg refuses) / float32 in float32, complex64
    in complex64, complex128 as is. LAPACK `?syevd` /
    `?heevd`. The result is kept with the matrix (a derived value) until it changes. With `k`,
    the k of largest magnitude only, out of core: as `eigh` with `k` (see there), without the
    vectors.

    Parameters
    ----------
    a : matrix or array-like
        Square.
    k : int or None
        None (the default): every eigenvalue, by the dense solver above. An integer: only the
        `k` of largest magnitude, by the top-k solver (see `eigh`).
    m : int or None
        With `k`: the Krylov subspace size (None: the solver's default, at least 2k). A larger
        `m` can converge in fewer passes and needs more memory.
    tol : float or None
        With `k`: the residual tolerance, in (0, 1) (None: 1e-6 for values alone and in single precision,
        1e-8 with vectors: "Dtypes and precision" in Linear Algebra Operations): every returned pair has
        ||a x - w x|| <= tol * |w| for its unit vector x, checked with a fresh product (below
        rounding level, about 64 eps sqrt(n) of the largest |w|, that level instead).
    dtype : dtype or None
        The working dtype (None: `a`'s own; float32 input is solved in float32, never promoted
        silently). `dtype="float64"` (complex128 for complex input: a real dtype for complex input
        raises TypeError, as it would drop the imaginary parts) solves in double precision,
        reading `a` as `a.astype(dtype)` does: one converted copy, made where the solver first
        reads it (in RAM, or a file past the memory limit, by the copy's own plan). With `k`
        and no `tol`, single-precision input (float16, float32, complex64) gives a
        `PyCausetWarning` (once per call site) that names this flag; a `tol` of your own, or the
        whole spectrum, gives none.

    Returns
    -------
    DenseVector
        Real, ascending (float32 or float64). With `k`: the same dtype, by descending magnitude, a
        different order (`w[-1]` is then the smallest in magnitude of the k; see `eigh`).

    Raises
    ------
    numpy.linalg.LinAlgError
        Not square. (An inf or nan element does not raise without `k`, as in NumPy: the values
        are LAPACK's, nan for an inf, and a nan may give finite values.)
    ValueError
        With `k`: k not in 1..n, m < 1, tol not in (0, 1), or a matrix that is not exactly
        symmetric (the top-k solver reads both triangles).
    TypeError
        `m` or `tol` without `k`; with `k`: k or m not an integer, or a complex matrix whose
        values are neither all real nor all imaginary.
    RuntimeError
        With `k`: an inf or nan in the matrix (a product is not finite), or no convergence to
        `tol` (the message says which remedy: a larger m or tol, or a scaled matrix).

    Examples
    --------
    import pycauset as pc

    S = pc.symmetric([ [2.0, 1.0], [1.0, 2.0] ])
    # the whole spectrum, ascending
    print(pc.eigvalsh(S))  # [1. 3.]
    # only the one of largest magnitude
    print(pc.eigvalsh(S, k=1))  # [3.]

    See Also
    --------
    eigh : eigenpairs of a symmetric or Hermitian matrix
    eigvals : eigenvalues of a general matrix
    eigvals_skew : the k largest eigenvalues of a skew-symmetric matrix
    svdvals : the singular values only
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """
    return _ops.eigvalsh(a, k, m, tol, dtype)


def eigvals_arnoldi(a: Any, k: int, m: int | None = None, tol: float | None = None, dtype: Any = None) -> Any:
    """The `k` eigenvalues of largest magnitude by a restarted Krylov method.

    `a` is read only through matrix-vector products, so it is never copied (a pending product
    `A @ B` is computed first, once): any structure and real dtype, in RAM or in a file, and
    lazy closures such as `C - C.T` read C's bits. A complex `a` whose values are all imaginary
    (the Pauli-Jordan iD, in any class) or all real is solved as that real matrix (read once into
    a real copy, unless it is a closure), the values times i or 1.
    Symmetric and antisymmetric input (both detected exactly: the class, else every element)
    take a block Krylov-Schur solver; everything else implicitly restarted Arnoldi (Spectra,
    MPL-2.0) while the matrix stays in memory, and the same block solver with a general
    projection (its complex values from the real Schur form, in conjugate pairs) where it is read
    past the memory (a view counts its own window): in memory Arnoldi is 3-12x faster on a
    crowded spectrum, past the memory a pass is a read of the file and the block solver needs
    about 7x fewer (the 4 largest eigenvalues of a 7.2 GB float64 file at 2.1x the free memory:
    69 passes and 441 s against 10 and 63 s; EIGEN_PAST_RAM.md). Both return the top k to `tol`;
    which one runs depends on the free memory, as every route past it. Deterministic: the
    starting vectors come from a fixed seed (the same on every
    platform), and for the lazy causal closures and the packed classes (symmetric, antisymmetric,
    triangular) the values do not depend on the thread count; a dense matrix's products go
    through BLAS, whose sums can change in the last digit with the thread count. Where the Krylov
    basis would span the whole space (n below the subspace size m, or k about n / 2 or more for
    symmetric and antisymmetric input) a dense solver gives the values, exactly, from less
    memory. A triangular (the causal matrix, `C.T`), diagonal or identity matrix's eigenvalues are its
    diagonal entries, read exactly without iterating; the zero matrix's are zeros.

    The cost is the number of passes over `a`: out of core, each one reads `a`'s file once. The
    lazy closures `k * (C - C.T)` and `k * (C + C.T)` of a causal matrix of 32,768 elements or
    more are multiplied by 4 vectors in one pass over C's bits (each product bit for bit the
    single one; out of core such a pass costs about one single product): the 10 largest
    eigenvalues of a 4D Pauli-Jordan matrix take 15-17 passes and a final check of about three
    passes' time (the Arnoldi solver this replaced took 31; n = 10^6, a 62.5 GB file: 5.7 minutes
    against 10.4 on a 10-core machine with an NVMe drive). Other matrices take one product per
    pass: about 30 for k = 10.

    Accuracy: a value is returned when its residual passes `tol` (see `tol`), which makes it an
    exact eigenvalue of a matrix within that residual of `a` (2-norm). For a normal `a`
    (symmetric, skew-symmetric such as `C - C.T`) that bounds its error. For a non-normal `a` it
    does not, and no residual test can: such a matrix's eigenvalues can move far under
    perturbations at rounding level. A causal matrix stored dense (nilpotent: every eigenvalue
    0) gives values of modulus 0.08-7 at n = 60-2,000, each an exact eigenvalue of a matrix
    within about 1e-15 ||a|| of it. For such matrices use `eigvals` (dense, balanced first:
    exact zeros there) or keep the triangular class. Every returned value is checked once more
    with a fresh product of its Ritz vector (Arnoldi's too: on a non-normal tridiagonal Toeplitz
    it converged to values of modulus 28-30 for a matrix of norm 3.7); a value that fails raises
    RuntimeError.

    Non-symmetric `a` (Arnoldi): every returned value is an eigenvalue to `tol`, but the set is
    the largest the method converged to, not certainly the k largest. Where many eigenvalues
    share nearly one modulus (the edge of a random matrix's spectrum: 53.59, 53.15, 53.08) it
    can return a slightly smaller one in place of a larger (n = 1025, k <= 10: about 1 value in
    7; SciPy's ARPACK `eigs` 1 in 3). No residual test detects a value that was never found; a
    larger m makes it rarer, and `eigvals` finds every eigenvalue where n allows.

    Repeated eigenvalues: a Krylov method sees as many copies of an eigenvalue as it has start
    vectors (one start vector spans one direction of each eigenspace). The symmetric and
    antisymmetric solver starts from blocks of 4, and when a converged value shows as many
    copies as its start vectors it adds 4 fresh random directions and goes on, so every copy
    among the k largest comes back (5 to 12 copies of one value; ten within 1e-9 of 1 among 390
    values in [-0.5, 0.5], k = 10: ten 1s). Arnoldi (general `a`) starts from one vector and
    can return a repeated eigenvalue once; `eigvals` finds every eigenvalue where n allows.

    Parameters
    ----------
    a : matrix
        Square, real.
    k : int
        How many eigenvalues (1 <= k <= n).
    m : int, optional
        The Krylov subspace size (vectors of length n kept; the block solver keeps two arrays of
        m, the vectors and their products: 1 GB at n = 10^6 and m = 64). Default: max(64, 2k + 16)
        for symmetric and antisymmetric `a` (blocks of 4 vectors, 16 from 8 GB stored: max(256,
        2k + 64); one vector would find one copy of a repeated eigenvalue), max(4k + 20, 60) for
        Arnoldi (non-symmetric input: on a crowded spectrum, such as a random matrix's disc, 2k + 1
        took 1-9x the restarts at random across tol and seeds, and more often returned a value
        just below the k-th largest). A given m,
        and the default, is raised to at least 2k + 2b for symmetric and antisymmetric `a` with
        blocks of b, to k + 2 and 2k + 1 for Arnoldi, and lowered to at most n.
    tol : float or None
        (None: 1e-6, as for every values-only call.)
        The relative residual each eigenvalue w must reach for its unit Ritz vector x:
        symmetric and antisymmetric `a`, `||a x - w x|| <= tol * max(|w|, 3.7e-11 |w_1|)` (w_1
        the largest), or `<= 64 eps sqrt(n) |w_1|`, the rounding level of a product, which a
        value near 0 (k above the rank) cannot get below (such a value is then accurate to
        that, absolutely); other `a` (Arnoldi), `||a x - w x|| <= tol * max(|w|, 3.7e-11)`,
        an absolute floor (a matrix of norm below about 1e-5 is better scaled up first).
        In (0, 1). For symmetric and other normal `a`, the relative accuracy of each
        eigenvalue. float32 `a` is multiplied in single precision: a tol below 1.19e-07 raises
        ValueError, and residuals stop near 1e-7 of the largest value: the floor is then
        `4 eps32 sqrt(n) |w_1|` (eps32 = 1.19e-07; 1.4e-5 of |w_1| at n = 900), the rounding of
        a single-precision product (convert to float64 for more digits). Scales from about
        1e-280 to 1e300 are handled (sums of squares are
        rescaled by powers of two, exactly); below that the products themselves lose digits
        (subnormal numbers), and the solver raises rather than return them.
    dtype : dtype or None
        The working dtype (None: `a`'s own; float32 input is solved in float32, never promoted
        silently). `dtype="float64"` (complex128 for complex input: a real dtype for complex input
        raises TypeError, as it would drop the imaginary parts) solves in double precision,
        reading `a` as `a.astype(dtype)` does. With no `tol`, single-precision input
        (float16, float32, complex64) gives a `PyCausetWarning` (once per call site) that names this
        flag; a `tol` of your own gives none.

    Returns
    -------
    DenseVector
        Length k, by descending magnitude (ties by real part, then imaginary part): real for
        symmetric `a`, complex otherwise; single precision (float32, complex64) for
        single-precision `a`, else double. Antisymmetric `a`: purely imaginary values
        (real parts exactly 0), each pair +i mu before -i mu.

    Raises
    ------
    RuntimeError
        No convergence to `tol` (increase m or tol), a value that failed its residual check
        (unconverged values are never returned), or an inf or nan in `a`.
    ValueError
        Non-square `a`, k / m below 1, k above n, `tol` not in (0, 1), or below
        float32's precision for float32 `a`.
    TypeError
        A complex matrix whose values are neither all real nor all imaginary, or k / m not an
        integer.

    Examples
    --------
    import numpy as np
    import pycauset as pc

    rng = np.random.default_rng(0)
    a = rng.standard_normal((300, 300))
    s = a + a.T
    w = pc.to_numpy(pc.eigvals_arnoldi(pc.matrix(s), k=5, tol=1e-10))
    ref = np.linalg.eigvalsh(s)
    assert np.allclose(w, ref[np.argsort(-np.abs(ref))][:5])

    See Also
    --------
    eigvals : eigenvalues of a general matrix
    eigvalsh : eigenvalues of a symmetric or Hermitian matrix
    eigvals_skew : the k largest eigenvalues of a skew-symmetric matrix
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """

    return _ops.eigvals_arnoldi(a, k, m, tol, dtype)


def eig(
    a: Any, *, k: int | None = None, m: int | None = None, tol: float | None = None, dtype: Any = None
) -> tuple[Any, Any]:
    """The eigenvalues and right eigenvectors of a general square matrix (NumPy's `linalg.eig`).

    Every dtype, structure and view, computed with integers and bool in
    float64, float16 (which NumPy's linalg refuses) / float32 in single precision, complex64 in
    complex64, complex128 as is. LAPACK `?geev`. The result is always complex, also when every
    eigenvalue is real (a deliberate difference: NumPy's `eig` then returns a real array).
    Single-precision input is solved in single
    precision (`sgeev` / `cgeev`); NumPy solves it in double and rounds the result, so its
    float32 eigenvalues are about 100x closer to the exact ones (n = 300: relative error 5e-8
    there, 4e-6 here). For those digits convert first: `pc.eig(a.astype("float64"))`
    (`"complex128"` for complex64). For real input, complex-conjugate eigenvalue pairs have
    complex-conjugate eigenvector columns, as NumPy. For symmetric or Hermitian input `eigh` is
    faster and exact in structure. The result is kept with the matrix (a derived value) until it changes.

    **Top-k (`k`).** `pc.eig(a, k=10)` returns only the 10 eigenpairs of largest magnitude,
    through matrix-vector products only: `a` is never copied, so it can be larger than RAM (a
    file-backed matrix, or a lazy closure over the causal bits). Symmetric and antisymmetric
    input (decided exactly) and the Pauli-Jordan iD take a block Krylov solver, any other real
    matrix implicitly restarted Arnoldi in memory and the block solver past it (a block of
    vectors a pass: one read of the file each; see
    `eigvals_arnoldi`). Order: descending magnitude, ties by the larger real
    part, then the larger imaginary part; values and vectors complex128. For a non-normal
    matrix a small residual does not bound the error (the causal matrix itself is nilpotent:
    its eigenvalues are its diagonal, 0, and its eigenvectors are not computed with `k`), and
    where many eigenvalues share nearly one modulus (the edge of a random matrix's spectrum)
    Arnoldi can return a slightly smaller one in place of a larger. A real antisymmetric D
    (the Pauli-Jordan D) gives each pair +i l before -i l; D's eigenvector for +i l is iD's for
    -l, so within each pair the columns come in the other order than `eigh(1j * D, k=k)`'s.

    **Repeated eigenvalues.** A Krylov solver sees as many copies of an eigenvalue as it has
    start vectors: the top-k solver of a symmetric or antisymmetric
    matrix (and of iD) starts from blocks of 4, and when a converged value shows
    4 copies (or 8, ...) it adds 4 fresh random directions and goes on, so every copy among the
    k largest comes back (for iD of `synthetic.product_order([12, 12, 12])`, k = 6: 266.72,
    -266.72, 96.04, 96.04, -96.04, -96.04, as NumPy; 5 to 12 copies of one value, and ten
    values within 1e-9 of each other, all found). Each probe costs about the passes of the first solve again. A
    general matrix takes Arnoldi, from one start vector: a repeated eigenvalue can come back
    once there, with no error; use the full decomposition (no `k`) for such a matrix.
    The residual bound holds relative to `|w|`; for an eigenvalue near 0 the residual is at
    rounding level of the largest one instead.

    Parameters
    ----------
    a : matrix or array-like
        Square.
    k : int or None
        None (the default): every eigenvalue, by the dense solver above. An integer: only the
        `k` of largest magnitude, by the top-k solver (see "Top-k" above).
    m : int or None
        With `k`: the Krylov subspace size (None: the solver's default, at least 2k). A larger
        `m` can converge in fewer passes and needs more memory.
    tol : float or None
        With `k`: the residual tolerance, in (0, 1) (None: 1e-6 for values alone and in single precision,
        1e-8 with vectors: "Dtypes and precision" in Linear Algebra Operations): every returned pair has
        ||a x - w x|| <= tol * |w| for its unit vector x, checked with a fresh product (below
        rounding level, about 64 eps sqrt(n) of the largest |w|, that level instead).
    dtype : dtype or None
        The working dtype (None: `a`'s own; float32 input is solved in float32, never promoted
        silently). `dtype="float64"` (complex128 for complex input: a real dtype for complex input
        raises TypeError, as it would drop the imaginary parts) solves in double precision,
        reading `a` as `a.astype(dtype)` does: one converted copy, made where the solver first
        reads it (in RAM, or a file past the memory limit, by the copy's own plan). With `k`
        and no `tol`, single-precision input (float16, float32, complex64) gives a
        `PyCausetWarning` (once per call site) that names this flag; a `tol` of your own, or the
        whole spectrum, gives none.

    Returns
    -------
    tuple
        `(w, v)`: `w` the eigenvalues, always complex (complex64 or complex128; NumPy: real when
        they all are), in LAPACK's order, `v` a
        complex matrix whose columns are the normalised right eigenvectors. With `k`: the k by
        descending magnitude, `v` n x k (complex64 for single-precision input, else complex128).

    Raises
    ------
    numpy.linalg.LinAlgError
        Not square, or an element is inf or nan (without `k`).
    ValueError
        With `k`: k not in 1..n, m < 1, tol not in (0, 1), or a triangular matrix (its
        eigenvectors are not computed with `k`).
    TypeError
        `m` or `tol` without `k`; with `k`: k or m not an integer, or a complex matrix whose
        values are neither all real nor all imaginary.
    RuntimeError
        With `k`: an inf or nan in the matrix (a product is not finite), or no convergence to
        `tol` (the message says which remedy: a larger m or tol, or a scaled matrix).

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [2.0, 1.0], [0.0, 3.0] ])
    w, v = pc.eig(A)
    # complex, as NumPy's eig of a real matrix may be
    print(w)  # [2.+0.j 3.+0.j]
    # zero: v[:, i] belongs to w[i]
    print(A @ v[:, 1] - v[:, 1] * w[1])  # [0.+0.j 0.+0.j]

    See Also
    --------
    eigvals : eigenvalues of a general matrix
    eigh : eigenpairs of a symmetric or Hermitian matrix
    eig_skew : the k largest eigenpairs of a skew-symmetric matrix
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """
    return _ops.eig(a, k, m, tol, dtype)


def eigvals(a: Any, *, k: int | None = None, m: int | None = None, tol: float | None = None, dtype: Any = None) -> Any:
    """The eigenvalues of a general square matrix (NumPy's `linalg.eigvals`).

    Every dtype, structure and view, computed with integers and bool in
    float64, float16 (which NumPy's linalg refuses) / float32 in single precision, complex64 in
    complex64, complex128 as is. LAPACK `?geev`; a triangular, diagonal or identity matrix's
    eigenvalues are its diagonal entries (exact, no solve). The result is always complex, also
    when every eigenvalue is real (a deliberate difference: NumPy's `eigvals` then returns a
    real array). Single-precision input is solved in
    single precision (`sgeev` / `cgeev`); NumPy solves it in double and rounds the result, so its
    float32 eigenvalues are about 100x closer to the exact ones (n = 300: relative error 5e-8
    there, 4e-6 here). For those digits convert first: `pc.eigvals(a.astype("float64"))`
    (`"complex128"` for complex64). For symmetric or Hermitian input prefer `eigvalsh`. With
    `k`, the k of largest magnitude only, out of core: as `eig` with `k` (see there), without
    the vectors.

    Parameters
    ----------
    a : matrix or array-like
        Square.
    k : int or None
        None (the default): every eigenvalue, by the dense solver above. An integer: only the
        `k` of largest magnitude, by the top-k solver (see `eig`).
    m : int or None
        With `k`: the Krylov subspace size (None: the solver's default, at least 2k). A larger
        `m` can converge in fewer passes and needs more memory.
    tol : float or None
        With `k`: the residual tolerance, in (0, 1) (None: 1e-6 for values alone and in single precision,
        1e-8 with vectors: "Dtypes and precision" in Linear Algebra Operations): every returned pair has
        ||a x - w x|| <= tol * |w| for its unit vector x, checked with a fresh product (below
        rounding level, about 64 eps sqrt(n) of the largest |w|, that level instead).
    dtype : dtype or None
        The working dtype (None: `a`'s own; float32 input is solved in float32, never promoted
        silently). `dtype="float64"` (complex128 for complex input: a real dtype for complex input
        raises TypeError, as it would drop the imaginary parts) solves in double precision,
        reading `a` as `a.astype(dtype)` does: one converted copy, made where the solver first
        reads it (in RAM, or a file past the memory limit, by the copy's own plan). With `k`
        and no `tol`, single-precision input (float16, float32, complex64) gives a
        `PyCausetWarning` (once per call site) that names this flag; a `tol` of your own, or the
        whole spectrum, gives none.

    Returns
    -------
    DenseVector
        Always complex (complex64 or complex128; NumPy: real when they all are), in LAPACK's order
        (a triangular, diagonal or identity
        matrix: the diagonal's order; NumPy promises no order either). With `k`: the same dtype, by
        descending magnitude.

    Raises
    ------
    numpy.linalg.LinAlgError
        Not square, or an element is inf or nan (without `k`).
    ValueError
        With `k`: k not in 1..n, m < 1 or tol not in (0, 1).
    TypeError
        `m` or `tol` without `k`; with `k`: k or m not an integer, or a complex matrix whose
        values are neither all real nor all imaginary.
    RuntimeError
        With `k`: an inf or nan in the matrix (a product is not finite), or no convergence to
        `tol` (the message says which remedy: a larger m or tol, or a scaled matrix).

    Examples
    --------
    import pycauset as pc

    R = pc.matrix([ [0.0, -1.0], [1.0, 0.0] ])   # a rotation by 90 degrees
    # +i and -i
    print(pc.eigvals(R))  # [0.+1.j 0.-1.j]

    See Also
    --------
    eig : eigenpairs of a general matrix
    eigvalsh : eigenvalues of a symmetric or Hermitian matrix
    eigvals_arnoldi : the k largest eigenvalues by a Krylov method
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """
    return _ops.eigvals(a, k, m, tol, dtype)


def eigvals_skew(a: Any, k: int) -> Any:
    """The `k` eigenvalues of largest magnitude of a real skew-symmetric matrix.

    A real skew-symmetric matrix (A = -A.T) has purely imaginary eigenvalues in +-i lambda pairs
    (and one zero for odd n), purely imaginary here (real parts exactly 0) and each pair exact
    (`-w` is the conjugate of `w`, bit for bit). Order: descending magnitude, and eigenvalues of
    equal magnitude (to 1e-12 of the largest) +i first: a simple pair is `+i lambda, -i lambda`,
    a twice repeated one `+i lambda, +i lambda, -i lambda, -i lambda`. They come from the top-k
    solver of `eig` with `k` (its block solver for antisymmetric input: matrix-vector products
    only, so a file-backed matrix or a lazy `0.5 * (C - C.T)` is never copied), to a residual of
    1e-10 of each `|w|` (the values to about 1e-14 of the largest; the vectors to about 1e-10
    over the gap to the next value), or from LAPACK's Hermitian solver on `iA` where that is
    faster (a small matrix, or `k` a fair share of n: the same rule as `eig`). n = 3,000, k = 4:
    under 1 s, where the whole dense solve took 3.0 s. A single-precision matrix is read in
    double precision.
    For the Pauli-Jordan iD (i times a real antisymmetric matrix, as `pauli_jordan` gives, or the
    same values stored as a dense complex matrix) the values are i times those of the real matrix
    (imaginary parts 0), each pair `-lambda` first; a complex matrix whose values are all real is
    taken as that real matrix.

    Parameters
    ----------
    a : matrix
        Square, real and exactly skew-symmetric.
    k : int
        How many (k > n gives n).

    Returns
    -------
    DenseVector
        Complex, by descending magnitude (equal magnitudes +i first), length min(k, n).

    Raises
    ------
    TypeError
        A complex matrix whose values are neither all real nor all imaginary (the Pauli-Jordan iD,
        i times a real antisymmetric matrix, is taken in any class, stored dense too).
    ValueError
        `a` not square, k < 1, or `a` not exactly skew-symmetric (every `A[i, j] == -A[j, i]` and a
        zero diagonal, checked element by element; the message names the first pair that
        differs), or a nan element (named as such).
    RuntimeError
        An infinite element ("the matrix has an inf or nan element", or a product that is not
        finite: as `eig` with `k`), or no convergence to the tolerance.

    Examples
    --------
    import pycauset as pc

    w = pc.eigvals_skew(pc.matrix([ [0.0, 2.0], [-2.0, 0.0] ]), 2)
    assert sorted(round(x.imag) for x in w) == [-2, 2]

    See Also
    --------
    eig_skew : the k largest eigenpairs of a skew-symmetric matrix
    eigvalsh : eigenvalues of a symmetric or Hermitian matrix
    eigvals_arnoldi : the k largest eigenvalues by a Krylov method
    pauli_jordan : the Pauli-Jordan matrix of a causal set
    [[guides/Pauli-Jordan.md|Pauli-Jordan]]
    """

    return _ops.eigvals_skew(a, k)


def eig_skew(a: Any, k: int) -> tuple[Any, Any]:
    """The `k` eigenpairs of largest magnitude of a real skew-symmetric matrix.

    A real skew-symmetric matrix (A = -A.T) has purely imaginary eigenvalues in +-i lambda pairs
    (and one zero for odd n), purely imaginary here (real parts exactly 0) and each pair exact
    (`-w` is the conjugate of `w`, bit for bit). Order: descending magnitude, and eigenvalues of
    equal magnitude (to 1e-12 of the largest) +i first: a simple pair is `+i lambda, -i lambda`,
    a twice repeated one `+i lambda, +i lambda, -i lambda, -i lambda`. They come from the top-k
    solver of `eig` with `k` (its block solver for antisymmetric input: matrix-vector products
    only, so a file-backed matrix or a lazy `0.5 * (C - C.T)` is never copied), to a residual of
    1e-10 of each `|w|` (the values to about 1e-14 of the largest; the vectors to about 1e-10
    over the gap to the next value), or from LAPACK's Hermitian solver on `iA` where that is
    faster (a small matrix, or `k` a fair share of n: the same rule as `eig`). n = 3,000, k = 4:
    under 1 s, where the whole dense solve took 3.0 s. A single-precision matrix is read in
    double precision. The eigenvectors are
    orthonormal. This is the diagonalisation that builds the
    Sorkin-Johnston vacuum W from the Pauli-Jordan matrix.
    For the Pauli-Jordan iD (i times a real antisymmetric matrix, as `pauli_jordan` gives, or the
    same values stored as a dense complex matrix) the values are i times those of the real matrix
    (imaginary parts 0), each pair `-lambda` first; a complex matrix whose values are all real is
    taken as that real matrix.

    Parameters
    ----------
    a : matrix
        Square, real and exactly skew-symmetric.
    k : int
        How many (k > n gives n).

    Returns
    -------
    tuple
        `(w, v)`: `w` the complex eigenvalues by descending magnitude (length min(k, n)); `v` the
        complex n x min(k, n) matrix of the matching eigenvectors, `A v_j = w_j v_j`.

    Raises
    ------
    TypeError
        A complex matrix whose values are neither all real nor all imaginary (the Pauli-Jordan iD,
        i times a real antisymmetric matrix, is taken in any class, stored dense too).
    ValueError
        `a` not square, k < 1, or `a` not exactly skew-symmetric (every `A[i, j] == -A[j, i]` and a
        zero diagonal, checked element by element; the message names the first pair that
        differs), or a nan element (named as such).
    RuntimeError
        An infinite element ("the matrix has an inf or nan element", or a product that is not
        finite: as `eig` with `k`), or no convergence to the tolerance.

    Examples
    --------
    import numpy as np
    import pycauset as pc

    a = np.array([ [0.0, 2.0], [-2.0, 0.0] ])
    w, v = pc.eig_skew(pc.matrix(a), 2)
    np.testing.assert_allclose(a @ np.asarray(v), np.asarray(v) * np.asarray(w), atol=1e-12)

    See Also
    --------
    eigvals_skew : the k largest eigenvalues of a skew-symmetric matrix
    eigh : eigenpairs of a symmetric or Hermitian matrix
    pauli_jordan : the Pauli-Jordan matrix of a causal set
    [[guides/Pauli-Jordan.md|Pauli-Jordan]]
    """

    return _ops.eig_skew(a, k)
