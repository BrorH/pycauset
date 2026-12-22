---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.eigh

```python
pycauset.eigh(a, b=None, *, type=1, k=None, m=None, tol=None)
```

The eigenvalues and eigenvectors of a real symmetric or complex Hermitian matrix (NumPy's `linalg.eigh`).

Only the lower triangle is read (NumPy's default `UPLO='L'`). Every dtype, structure and
view, in NumPy's LAPACK dtype: integers and bool in float64,
float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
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
32,768 elements, max(30, 2k + 2) otherwise), the n x k result, and for a file-backed matrix the read buffers of the
passes (up to a quarter of the free memory): n = 10^6, k = 10: about 1 GB plus the
buffers. Order: descending magnitude, ties (magnitudes equal to rounding) positive first.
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

**Repeated eigenvalues: the top-k solver can return fewer copies than there are, with no
error.** A Krylov solver sees as many copies of an eigenvalue as it multiplies vectors in a
pass (one for every matrix but the causal closures from 32,768 elements, which take 4): an
eigenvalue repeated exactly among the k largest can come back once, and the next distinct
value follows in its place (for iD of `synthetic.product_order([12, 12, 12])`, k = 6:
266.72, -266.72, 96.04, -96.04, 62.08, -62.08, where NumPy has 266.72, -266.72, 96.04,
96.04, -96.04, -96.04). Every returned pair is a true
eigenpair; what is missing cannot be detected from them. Symmetric structures do this
(lattices, grids, product orders, highly regular posets); a sprinkle in practice does not.
For such matrices use the full decomposition (no `k`). Eigenvalues closer than `tol`
resolves behave the same way (as for `eigvals_arnoldi`, whose page has the measurements).
The residual bound holds relative to `|w|`; for an eigenvalue near 0 the residual is at
rounding level of the largest one instead.

**Generalized problem (`b`).** `pc.eigh(a, b)` solves `a v = w b v` (SciPy's
`linalg.eigh(a, b)` with its default driver `gvd`: LAPACK `?sygvd` / `?hegvd`), reading the
lower triangles of `a` and `b`; `type=2` solves `a b v = w v` and `type=3` `b a v = w v`. `b`
must be Hermitian positive definite (else LinAlgError, with SciPy's message). The values are
ascending; the vectors are b-orthonormal, `v^H b v = I` (type 3: `v^H b^-1 v = I`), not
orthonormal. Every dtype, structure and view of either, in the LAPACK dtype of the pair (as
`solve`). In RAM, as the standard solve, with both copies (about 4 times the n x n matrix);
not kept as a derived value, and `k` does not apply.

## Parameters

* **a** (*matrix or array-like*): Square.
* **b** (*matrix or array-like or None*): None (the default): the standard problem. A Hermitian positive definite n x n matrix: the generalized problem of SciPy's `linalg.eigh(a, b)` (see "Generalized problem").
* **type** (*int*): With `b`: 1 (the default) `a v = w b v`, 2 `a b v = w v`, 3 `b a v = w v` (SciPy's).
* **k** (*int or None*): None (the default): every eigenvalue, by the dense solver above. An integer: only the `k` of largest magnitude, by the top-k solver (see "Top-k" above).
* **m** (*int or None*): With `k`: the Krylov subspace size (None: the solver's default, at least 2k). A larger `m` can converge in fewer passes and needs more memory.
* **tol** (*float or None*): With `k`: the residual tolerance, in (0, 1) (None: 1e-6): every returned pair has ||a x - w x|| <= tol * |w| for its unit vector x, checked with a fresh product (below rounding level, about 64 eps sqrt(n) of the largest |w|, that level instead).

## Returns

* **tuple**: `(w, v)`: `w` the real eigenvalues, ascending (float32 or float64); `v` a matrix whose columns are the orthonormal eigenvectors, in the LAPACK dtype. With `k`: `w` the k values by descending magnitude, `v` n x k.

## Raises

* **numpy.linalg.LinAlgError**: Not square.
* **ValueError**: With `k`: k not in 1..n, m < 1, tol not in (0, 1), or a matrix that is not exactly symmetric (the top-k solver reads both triangles).
* **TypeError**: `m` or `tol` without `k`; with `k`: k or m not an integer, or a complex matrix whose values are neither all real nor all imaginary.
* **RuntimeError**: With `k`: an inf or nan in the matrix (a product is not finite), or no convergence to `tol` (the message says which remedy: a larger m or tol, or a scaled matrix).

## Examples

```python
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
```

## See also

* [[docs/functions/pycauset.eigvalsh.md|pycauset.eigvalsh]]: eigenvalues of a symmetric or Hermitian matrix
* [[docs/functions/pycauset.eig.md|pycauset.eig]]: eigenpairs of a general matrix
* [[docs/functions/pycauset.eig_skew.md|pycauset.eig_skew]]: the k largest eigenpairs of a skew-symmetric matrix
* [[docs/functions/pycauset.svd.md|pycauset.svd]]: the singular value decomposition
* [[docs/functions/pycauset.pauli_jordan.md|pycauset.pauli_jordan]]: the Pauli-Jordan matrix of a causal set
* [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
