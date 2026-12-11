---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.eigvals

```python
pycauset.eigvals(a, *, k=None, m=None, tol=None)
```

The eigenvalues of a general square matrix (NumPy's `linalg.eigvals`).

Every dtype, structure and view, computed in NumPy's result dtype: integers and bool in
float64, float16 / float32 in single precision, complex_float16 / complex_float32 in
complex64, complex128 as is. LAPACK `?geev`; a triangular, diagonal or identity matrix's
eigenvalues are its diagonal entries (exact, no solve). Single-precision input is solved in
single precision (`sgeev` / `cgeev`); NumPy solves it in double and rounds the result, so its
float32 eigenvalues are about 100x closer to the exact ones (n = 300: relative error 5e-8
there, 4e-6 here). For those digits convert first: `pc.eigvals(a.astype("float64"))`
(`"complex128"` for complex64). For symmetric or Hermitian input prefer `eigvalsh`. With
`k`, the k of largest magnitude only, out of core: as `eig` with `k` (see there), without
the vectors.

## Parameters

* **a** (*matrix or array-like*): Square.
* **k** (*int or None*): None (the default): every eigenvalue, by the dense solver above. An integer: only the `k` of largest magnitude, by the top-k solver (see "Top-k" above).
* **m** (*int or None*): With `k`: the Krylov subspace size (None: the solver's default, at least 2k). A larger `m` can converge in fewer passes and needs more memory.
* **tol** (*float or None*): With `k`: the residual tolerance, in (0, 1) (None: 1e-6): every returned pair has ||a x - w x|| <= tol * |w| for its unit vector x, checked with a fresh product (below rounding level, about 64 eps sqrt(n) of the largest |w|, that level instead).

## Returns

* **DenseVector**: Complex (complex64 or complex128), in LAPACK's order (a triangular, diagonal or identity matrix: the diagonal's order; NumPy promises no order either). With `k`: complex128, by descending magnitude.

## Raises

* **numpy.linalg.LinAlgError**: Not square, or an element is inf or nan (without `k`).
* **ValueError**: With `k`: k not in 1..n, m < 1, tol not in (0, 1), a matrix that is not symmetric (eigh, eigvalsh), or the eigenvectors of a triangular matrix (eig).
* **TypeError**: With `k`: k or m not an integer, or a complex matrix whose values are neither all real nor all imaginary.
* **RuntimeError**: With `k`: an inf or nan in the matrix (a product is not finite), or no convergence to `tol` (the message says which remedy: a larger m or tol, or a scaled matrix).

## Examples

```python
import pycauset as pc

w = pc.eigvals(pc.matrix([ [2.0, 1.0], [0.0, 3.0] ]))
assert sorted(x.real for x in w) == [2.0, 3.0]
```

## See also

* [[docs/functions/pycauset.eig.md|pycauset.eig]]: with the eigenvectors
* [[docs/functions/pycauset.eigvalsh.md|pycauset.eigvalsh]]: symmetric / Hermitian
