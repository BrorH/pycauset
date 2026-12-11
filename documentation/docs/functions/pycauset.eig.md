---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.eig

```python
pycauset.eig(a, *, k=None, m=None, tol=None)
```

The eigenvalues and right eigenvectors of a general square matrix (NumPy's `linalg.eig`).

Every dtype, structure and view, computed in NumPy's result dtype: integers and bool in
float64, float16 / float32 in single precision, complex_float16 / complex_float32 in
complex64, complex128 as is. LAPACK `?geev`. Single-precision input is solved in single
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
matrix implicitly restarted Arnoldi. Order: descending magnitude, ties by the larger real
part, then the larger imaginary part; values and vectors complex128. For a non-normal
matrix a small residual does not bound the error (the causal matrix itself is nilpotent:
its eigenvalues are its diagonal, 0, and its eigenvectors are not computed with `k`), and
where many eigenvalues share nearly one modulus (the edge of a random matrix's spectrum)
Arnoldi can return a slightly smaller one in place of a larger.

Limits of the top-k solver (as `eigvals_arnoldi`'s, whose page has the measurements): with
one product per pass (every matrix but the large causal closures, which take 4) an
eigenvalue repeated exactly among the k largest comes back once and the next distinct value
follows (a lattice such as `synthetic.product_order([4, 4, 4])` has such repeats; a sprinkle
in practice none); eigenvalues closer than `tol` resolves likewise. No residual test detects
a value that was never found: for such spectra use the full decomposition (no `k`).
The residual bound holds relative to `|w|`; for an eigenvalue near 0 the residual is at
rounding level of the largest one instead.

## Parameters

* **a** (*matrix or array-like*): Square.
* **k** (*int or None*): None (the default): every eigenvalue, by the dense solver above. An integer: only the `k` of largest magnitude, by the top-k solver (see "Top-k" above).
* **m** (*int or None*): With `k`: the Krylov subspace size (None: the solver's default, at least 2k). A larger `m` can converge in fewer passes and needs more memory.
* **tol** (*float or None*): With `k`: the residual tolerance, in (0, 1) (None: 1e-6): every returned pair has ||a x - w x|| <= tol * |w| for its unit vector x, checked with a fresh product (below rounding level, about 64 eps sqrt(n) of the largest |w|, that level instead).

## Returns

* **tuple**: `(w, v)`: `w` the complex eigenvalues (complex64 or complex128) in LAPACK's order, `v` a complex matrix whose columns are the normalised right eigenvectors. With `k`: the k by descending magnitude, `v` n x k (complex128).

## Raises

* **numpy.linalg.LinAlgError**: Not square.
* **ValueError**: With `k`: k not in 1..n, m < 1, tol not in (0, 1), a matrix that is not symmetric (eigh, eigvalsh), or the eigenvectors of a triangular matrix (eig).
* **TypeError**: With `k`: k or m not an integer, or a complex matrix whose values are neither all real nor all imaginary.
* **RuntimeError**: With `k`: an inf or nan in the matrix (a product is not finite), or no convergence to `tol` (the message says which remedy: a larger m or tol, or a scaled matrix).

## Examples

```python
import numpy as np
import pycauset as pc

a = np.array([ [2.0, 1.0], [0.0, 3.0] ])
w, v = pc.eig(pc.matrix(a))
np.testing.assert_allclose(a @ np.asarray(v), np.asarray(v) * np.asarray(w), atol=1e-12)
```

## See also

* [[docs/functions/pycauset.eigvals.md|pycauset.eigvals]]: the eigenvalues only
* [[docs/functions/pycauset.eigh.md|pycauset.eigh]]: symmetric / Hermitian
