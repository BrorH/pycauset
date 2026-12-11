---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.eigh

```python
pycauset.eigh(a, *, k=None, m=None, tol=None)
```

The eigenvalues and eigenvectors of a real symmetric or complex Hermitian matrix (NumPy's `linalg.eigh`).

Only the lower triangle is read (NumPy's default `UPLO='L'`). Every dtype, structure and
view, in NumPy's LAPACK dtype: integers and bool in float64,
float16 / float32 in float32, complex_float16 / complex_float32 in complex64, complex128 as is. LAPACK `?syevd` /
`?heevd`. The result is kept with the matrix (a derived value) until it changes.

**Top-k (`k`).** `pc.eigh(a, k=10)` returns only the 10 eigenpairs of largest magnitude, by
a block Krylov solver that reads `a` through matrix-vector products only: `a` is never
copied, so it can be larger than RAM (a file-backed matrix, or the lazy Pauli-Jordan
operator `pc.pauli_jordan(c)` over the causal bits). Its memory is about 2k vectors of
length n plus the n x k result (n = 10^6, k = 10: about 0.5 GB). Order: descending
magnitude, ties positive first. Accepted: a real matrix that is exactly symmetric, and the
Pauli-Jordan matrix iD = i times a real antisymmetric one (complex eigenvectors). The
values are float64, the vectors float64 (real input) or complex128 (iD). An eigenvector's
error is about its residual divided by the gap to the nearest other eigenvalue; within a
repeated eigenvalue any orthonormal basis of its eigenspace is returned. Without `k` the
whole matrix must fit in RAM (n = 40,000 complex: about 13 GB for the values, two to three
times that with vectors).

## Parameters

* **a** (*matrix or array-like*): Square.
* **k** (*int or None*): None (the default): every eigenvalue, by the dense solver above. An integer: only the `k` of largest magnitude, by the top-k solver (see "Top-k" above).
* **m** (*int or None*): With `k`: the Krylov subspace size (None: the solver's default, at least 2k). A larger `m` can converge in fewer passes and needs more memory.
* **tol** (*float or None*): With `k`: the residual tolerance (None: 1e-6): every returned pair has ||a x - w x|| <= tol * |w| for its unit vector x, checked with a fresh product.

## Returns

* **tuple**: `(w, v)`: `w` the real eigenvalues, ascending (float32 or float64); `v` a matrix whose columns are the orthonormal eigenvectors, in the LAPACK dtype. With `k`: `w` the k values by descending magnitude, `v` n x k.

## Raises

* **numpy.linalg.LinAlgError**: Not square.

## Examples

```python
import pycauset as pc

w, v = pc.eigh(pc.matrix([ [2.0, 1.0], [1.0, 2.0] ]))
assert list(w) == [1.0, 3.0]

iD = pc.pauli_jordan(pc.causet(2000, seed=1))
w, v = pc.eigh(iD, k=4)            # the 4 largest |eigenvalues| and their eigenvectors
```

## See also

* [[docs/functions/pycauset.eigvalsh.md|pycauset.eigvalsh]]: the eigenvalues only
* [[docs/functions/pycauset.eig.md|pycauset.eig]]: general matrices
