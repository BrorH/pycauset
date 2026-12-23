---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.eig

```python
pycauset.eig(a, *, k=None, m=None, tol=None, dtype=None)
```

The eigenvalues and right eigenvectors of a general square matrix (NumPy's `linalg.eig`).

Every dtype, structure and view, computed with integers and bool in
float64, float16 (which NumPy's linalg refuses) / float32 in single precision, complex_float16 / complex_float32 in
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
matrix implicitly restarted Arnoldi. Order: descending magnitude, ties by the larger real
part, then the larger imaginary part; values and vectors complex128. For a non-normal
matrix a small residual does not bound the error (the causal matrix itself is nilpotent:
its eigenvalues are its diagonal, 0, and its eigenvectors are not computed with `k`), and
where many eigenvalues share nearly one modulus (the edge of a random matrix's spectrum)
Arnoldi can return a slightly smaller one in place of a larger. A real antisymmetric D
(the Pauli-Jordan D) gives each pair +i l before -i l; D's eigenvector for +i l is iD's for
-l, so within each pair the columns come in the other order than `eigh(1j * D, k=k)`'s.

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

## Parameters

* **a** (*matrix or array-like*): Square.
* **k** (*int or None*): None (the default): every eigenvalue, by the dense solver above. An integer: only the `k` of largest magnitude, by the top-k solver (see "Top-k" above).
* **m** (*int or None*): With `k`: the Krylov subspace size (None: the solver's default, at least 2k). A larger `m` can converge in fewer passes and needs more memory.
* **tol** (*float or None*): With `k`: the residual tolerance, in (0, 1) (None: 1e-6 for eigvalsh and in single precision, 1e-10 otherwise: "Dtypes and precision" in Linear Algebra Operations): every returned pair has ||a x - w x|| <= tol * |w| for its unit vector x, checked with a fresh product (below rounding level, about 64 eps sqrt(n) of the largest |w|, that level instead).
* **dtype** (*dtype or None*): The working dtype (None: `a`'s own; float32 input is solved in float32, never promoted silently). `dtype="float64"` (complex128 for complex input: a real dtype for complex input raises TypeError, as it would drop the imaginary parts) solves in double precision, reading `a` as `a.astype(dtype)` does: one converted copy, made where the solver first reads it (in RAM, or a file past the memory limit, by the copy's own plan). With `k` and no `tol`, single-precision input (float16, float32, complex64) gives a `PyCausetWarning` (once per call site) that names this flag; a `tol` of your own, or the whole spectrum, gives none.

## Returns

* **tuple**: `(w, v)`: `w` the eigenvalues, always complex (complex64 or complex128; NumPy: real when they all are), in LAPACK's order, `v` a complex matrix whose columns are the normalised right eigenvectors. With `k`: the k by descending magnitude, `v` n x k (complex64 for single-precision input, else complex128).

## Raises

* **numpy.linalg.LinAlgError**: Not square, or an element is inf or nan (without `k`).
* **ValueError**: With `k`: k not in 1..n, m < 1, tol not in (0, 1), or a triangular matrix (its eigenvectors are not computed with `k`).
* **TypeError**: `m` or `tol` without `k`; with `k`: k or m not an integer, or a complex matrix whose values are neither all real nor all imaginary.
* **RuntimeError**: With `k`: an inf or nan in the matrix (a product is not finite), or no convergence to `tol` (the message says which remedy: a larger m or tol, or a scaled matrix).

## Examples

```python
import pycauset as pc

A = pc.matrix([ [2.0, 1.0], [0.0, 3.0] ])
w, v = pc.eig(A)
# complex, as NumPy's eig of a real matrix may be
print(w)  # [2.+0.j 3.+0.j]
# zero: v[:, i] belongs to w[i]
print(A @ v[:, 1] - v[:, 1] * w[1])  # [0.+0.j 0.+0.j]
```

## See also

* [[docs/functions/pycauset.eigvals.md|pycauset.eigvals]]: eigenvalues of a general matrix
* [[docs/functions/pycauset.eigh.md|pycauset.eigh]]: eigenpairs of a symmetric or Hermitian matrix
* [[docs/functions/pycauset.eig_skew.md|pycauset.eig_skew]]: the k largest eigenpairs of a skew-symmetric matrix
* [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
