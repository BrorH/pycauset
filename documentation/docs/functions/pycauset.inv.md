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
Structure is kept where it is exact: an upper triangular matrix inverts to a `TriangularMatrix`,
a diagonal one to a `DiagonalMatrix`, an identity to `1/scale`; a scaled view inverts with the
reciprocal scale. The inverse is kept with the matrix (a derived value, while it is in RAM
and at most 64 MB) until the matrix changes.

## Parameters

* **a** (*matrix or array-like*): Square.

## Returns

* **matrix**: The inverse, in the LAPACK dtype.

## Raises

* **numpy.linalg.LinAlgError**: Not square, or singular (a zero pivot; every strictly triangular matrix, such as a causal matrix).

## Examples

```python
import numpy as np
import pycauset as pc

A = pc.matrix([ [4.0, 7.0], [2.0, 6.0] ])
np.testing.assert_allclose(np.asarray(pc.inv(A)), [ [0.6, -0.7], [-0.2, 0.4] ])
assert type(pc.inv(pc.diag([2.0, 4.0]))).__name__ == "DiagonalMatrix"
```

## See also

* [[docs/functions/pycauset.solve.md|pycauset.solve]]: a linear system (cheaper than inv(a) @ b)
* [[docs/functions/pycauset.pinv.md|pycauset.pinv]]: the pseudoinverse
