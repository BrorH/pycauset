---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.cholesky

```python
pycauset.cholesky(a)
```

The Cholesky factor L, `L @ L.H = a`, of a symmetric / Hermitian positive-definite matrix.

As NumPy's `linalg.cholesky`: only the lower triangle is read; L is a lower `TriangularMatrix`
(a transposed view of an upper triangle), in the LAPACK dtype.
Every dtype, structure and view, in NumPy's LAPACK dtype: integers and bool in float64,
float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
in complex64, complex128 as is. LAPACK `?potrf`.

## Parameters

* **a** (*matrix or array-like*): Square.

## Returns

* **TriangularMatrix**: L, lower triangular.

## Raises

* **numpy.linalg.LinAlgError**: Not positive definite, or not square.

## Examples

```python
import pycauset as pc

A = pc.symmetric([ [4.0, 2.0], [2.0, 3.0] ])
L = pc.cholesky(A)
print(L)                         # lower triangular
# [ [2.         0.        ]
#   [1.         1.41421356]]
print(L @ L.T)                   # A again
# [ [4. 2.]
#   [2. 3.]]
```

## See also

* [[docs/functions/pycauset.lu.md|pycauset.lu]]: the LU decomposition with pivoting
* [[docs/functions/pycauset.eigh.md|pycauset.eigh]]: eigenpairs of a symmetric or Hermitian matrix
* [[docs/functions/pycauset.solve.md|pycauset.solve]]: the solution of a @ x = b
* [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
