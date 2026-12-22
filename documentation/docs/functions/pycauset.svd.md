---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.svd

```python
pycauset.svd(a, full_matrices=True, compute_uv=True)
```

The singular value decomposition `a = U @ diag(S) @ Vh` (NumPy's `linalg.svd`): `?gesdd`.

Any shape. Every dtype, structure and view, in NumPy's LAPACK dtype: integers and bool in float64,
float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
in complex64, complex128 as is. LAPACK runs on NumPy's layout (a column-major copy): in double
precision U and Vh are NumPy's, signs included (bit for bit with the same LAPACK build); in
single precision they follow the engine's LAPACK build, which can differ from NumPy's in the
last digits and in a vector's sign.

## Parameters

* **a** (*matrix or array-like*): m x n.
* **full_matrices** (*bool*): U m x m and Vh n x n (True), or m x k and k x n (k = min(m, n)).
* **compute_uv** (*bool*): False returns S only (as `svdvals`).

## Returns

* **tuple or DenseVector**: `(U, S, Vh)`, S the k singular values descending (real, also for complex input); or S.

## Raises

* **numpy.linalg.LinAlgError**: A matrix with an infinite or nan element raises `numpy.linalg.LinAlgError("SVD did not converge")` on every platform (LAPACK's SVD is undefined there; NumPy's answer depends on the platform's LAPACK).

## Examples

```python
import pycauset as pc

A = pc.matrix([ [3.0, 0.0], [4.0, 5.0] ])
U, S, Vh = pc.svd(A)
# descending
print(S)  # [6.70820393 2.23606798]
# A again, to rounding
print(pc.norm(U @ pc.diag(S) @ Vh - A) < 1e-12)  # True
```

## See also

* [[docs/functions/pycauset.svdvals.md|pycauset.svdvals]]: the singular values only
* [[docs/functions/pycauset.pinv.md|pycauset.pinv]]: the Moore-Penrose pseudoinverse
* [[docs/functions/pycauset.matrix_rank.md|pycauset.matrix_rank]]: the numerical rank
* [[docs/functions/pycauset.eigh.md|pycauset.eigh]]: eigenpairs of a symmetric or Hermitian matrix
* [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
