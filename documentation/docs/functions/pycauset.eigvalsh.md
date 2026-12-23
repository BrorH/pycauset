---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.eigvalsh

```python
pycauset.eigvalsh(a, *, k=None, m=None, tol=None, dtype=None)
```

The eigenvalues of a real symmetric or complex Hermitian matrix (NumPy's `linalg.eigvalsh`).

Only the lower triangle is read (NumPy's default `UPLO='L'`). Every dtype, structure and
view, in NumPy's LAPACK dtype: integers and bool in float64,
float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
in complex64, complex128 as is. LAPACK `?syevd` /
`?heevd`. The result is kept with the matrix (a derived value) until it changes. With `k`,
the k of largest magnitude only, out of core: as `eigh` with `k` (see there), without the
vectors.

## Parameters

* **a** (*matrix or array-like*): Square.
* **k** (*int or None*): None (the default): every eigenvalue, by the dense solver above. An integer: only the `k` of largest magnitude, by the top-k solver (see `eigh`).
* **m** (*int or None*): With `k`: the Krylov subspace size (None: the solver's default, at least 2k). A larger `m` can converge in fewer passes and needs more memory.
* **tol** (*float or None*): With `k`: the residual tolerance, in (0, 1) (None: 1e-6 for values alone and in single precision, 1e-8 with vectors: "Dtypes and precision" in Linear Algebra Operations): every returned pair has ||a x - w x|| <= tol * |w| for its unit vector x, checked with a fresh product (below rounding level, about 64 eps sqrt(n) of the largest |w|, that level instead).
* **dtype** (*dtype or None*): The working dtype (None: `a`'s own; float32 input is solved in float32, never promoted silently). `dtype="float64"` (complex128 for complex input: a real dtype for complex input raises TypeError, as it would drop the imaginary parts) solves in double precision, reading `a` as `a.astype(dtype)` does: one converted copy, made where the solver first reads it (in RAM, or a file past the memory limit, by the copy's own plan). With `k` and no `tol`, single-precision input (float16, float32, complex64) gives a `PyCausetWarning` (once per call site) that names this flag; a `tol` of your own, or the whole spectrum, gives none.

## Returns

* **DenseVector**: Real, ascending (float32 or float64). With `k`: the same dtype, by descending magnitude, a different order (`w[-1]` is then the smallest in magnitude of the k; see `eigh`).

## Raises

* **numpy.linalg.LinAlgError**: Not square. (An inf or nan element does not raise without `k`, as in NumPy: the values are LAPACK's, nan for an inf, and a nan may give finite values.)
* **ValueError**: With `k`: k not in 1..n, m < 1, tol not in (0, 1), or a matrix that is not exactly symmetric (the top-k solver reads both triangles).
* **TypeError**: `m` or `tol` without `k`; with `k`: k or m not an integer, or a complex matrix whose values are neither all real nor all imaginary.
* **RuntimeError**: With `k`: an inf or nan in the matrix (a product is not finite), or no convergence to `tol` (the message says which remedy: a larger m or tol, or a scaled matrix).

## Examples

```python
import pycauset as pc

S = pc.symmetric([ [2.0, 1.0], [1.0, 2.0] ])
# the whole spectrum, ascending
print(pc.eigvalsh(S))  # [1. 3.]
# only the one of largest magnitude
print(pc.eigvalsh(S, k=1))  # [3.]
```

## See also

* [[docs/functions/pycauset.eigh.md|pycauset.eigh]]: eigenpairs of a symmetric or Hermitian matrix
* [[docs/functions/pycauset.eigvals.md|pycauset.eigvals]]: eigenvalues of a general matrix
* [[docs/functions/pycauset.eigvals_skew.md|pycauset.eigvals_skew]]: the k largest eigenvalues of a skew-symmetric matrix
* [[docs/functions/pycauset.svdvals.md|pycauset.svdvals]]: the singular values only
* [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
