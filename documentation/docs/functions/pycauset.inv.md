---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.inv

```python
pycauset.inv(a)
```

The inverse of a square matrix (NumPy's `linalg.inv`). `invert` is element-wise NOT.

NumPy's algorithm: LU with partial pivoting (the factorization of LAPACK `?getrf`, then
triangular solves on A X = I).
Every dtype, structure and view, in NumPy's LAPACK dtype: integers and bool in float64,
float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
in complex64, complex128 as is.
Structure is kept: a triangular matrix (upper, or a lower view) inverts to a `TriangularMatrix`,
a diagonal one to a `DiagonalMatrix`, an identity to `1/scale`, a symmetric, antisymmetric,
Hermitian or skew-Hermitian one to its own class (the solve's rounding in the half that is not
stored is dropped); a scaled view inverts with the reciprocal scale. The inverse is kept with
the matrix (a derived value, while it is in RAM and at most 64 MB) until the matrix changes.

## Parameters

* **a** (*matrix or array-like*): Square.

## Returns

* **matrix**: The inverse, in the LAPACK dtype.

## Raises

* **numpy.linalg.LinAlgError**: Not square, or singular (a zero pivot; every strictly triangular matrix, such as a causal matrix).

## Examples

```python
import pycauset as pc

A = pc.matrix([ [4.0, 7.0], [2.0, 6.0] ])
print(pc.inv(A))
# [ [ 0.6 -0.7]
#   [-0.2  0.4]]
# the identity, to rounding
print(pc.norm(pc.inv(A) @ A - pc.identity(2)) < 1e-12)  # True
D = pc.inv(pc.diag([2.0, 4.0]))  # the inverse of a diagonal matrix stays diagonal
print(type(D).__name__)  # DiagonalMatrix
print(D)
# [ [0.5  0.  ]
#   [0.   0.25]]
```

## See also

* [[docs/functions/pycauset.solve.md|pycauset.solve]]: a linear system (cheaper than inv(a) @ b)
* [[docs/functions/pycauset.pinv.md|pycauset.pinv]]: the Moore-Penrose pseudoinverse
* [[docs/functions/pycauset.det.md|pycauset.det]]: the determinant
* [[docs/functions/pycauset.matrix_power.md|pycauset.matrix_power]]: an integer power by repeated squaring
* [[docs/functions/pycauset.invert.md|pycauset.invert]]: element-wise NOT, not the inverse
* [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
