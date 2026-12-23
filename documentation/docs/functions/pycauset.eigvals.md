---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.eigvals

```python
pycauset.eigvals(a, *, k=None, m=None, tol=None, dtype=None)
```

The eigenvalues of a general square matrix (NumPy's `linalg.eigvals`).

Every dtype, structure and view, computed with integers and bool in
float64, float16 (which NumPy's linalg refuses) / float32 in single precision, complex_float16 / complex_float32 in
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

## Parameters

* **a** (*matrix or array-like*): Square.
* **k** (*int or None*): None (the default): every eigenvalue, by the dense solver above. An integer: only the `k` of largest magnitude, by the top-k solver (see `eig`).
* **m** (*int or None*): With `k`: the Krylov subspace size (None: the solver's default, at least 2k). A larger `m` can converge in fewer passes and needs more memory.
* **tol** (*float or None*): With `k`: the residual tolerance, in (0, 1) (None: 1e-6 for values alone and in single precision, 1e-8 with vectors: "Dtypes and precision" in Linear Algebra Operations): every returned pair has ||a x - w x|| <= tol * |w| for its unit vector x, checked with a fresh product (below rounding level, about 64 eps sqrt(n) of the largest |w|, that level instead).
* **dtype** (*dtype or None*): The working dtype (None: `a`'s own; float32 input is solved in float32, never promoted silently). `dtype="float64"` (complex128 for complex input: a real dtype for complex input raises TypeError, as it would drop the imaginary parts) solves in double precision, reading `a` as `a.astype(dtype)` does: one converted copy, made where the solver first reads it (in RAM, or a file past the memory limit, by the copy's own plan). With `k` and no `tol`, single-precision input (float16, float32, complex64) gives a `PyCausetWarning` (once per call site) that names this flag; a `tol` of your own, or the whole spectrum, gives none.

## Returns

* **DenseVector**: Always complex (complex64 or complex128; NumPy: real when they all are), in LAPACK's order (a triangular, diagonal or identity matrix: the diagonal's order; NumPy promises no order either). With `k`: the same dtype, by descending magnitude.

## Raises

* **numpy.linalg.LinAlgError**: Not square, or an element is inf or nan (without `k`).
* **ValueError**: With `k`: k not in 1..n, m < 1 or tol not in (0, 1).
* **TypeError**: `m` or `tol` without `k`; with `k`: k or m not an integer, or a complex matrix whose values are neither all real nor all imaginary.
* **RuntimeError**: With `k`: an inf or nan in the matrix (a product is not finite), or no convergence to `tol` (the message says which remedy: a larger m or tol, or a scaled matrix).

## Examples

```python
import pycauset as pc

R = pc.matrix([ [0.0, -1.0], [1.0, 0.0] ])   # a rotation by 90 degrees
# +i and -i
print(pc.eigvals(R))  # [0.+1.j 0.-1.j]
```

## See also

* [[docs/functions/pycauset.eig.md|pycauset.eig]]: eigenpairs of a general matrix
* [[docs/functions/pycauset.eigvalsh.md|pycauset.eigvalsh]]: eigenvalues of a symmetric or Hermitian matrix
* [[docs/functions/pycauset.eigvals_arnoldi.md|pycauset.eigvals_arnoldi]]: the k largest eigenvalues by a Krylov method
* [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
