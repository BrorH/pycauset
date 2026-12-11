---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.solve

```python
pycauset.solve(a, b)
```

The solution X of `a @ X = b` (NumPy's `linalg.solve`).

NumPy's algorithm: LU with partial pivoting (the factorization of LAPACK `?getrf`, then
triangular solves) in the operands'
common LAPACK dtype; a triangular or diagonal `a` is one triangular solve. Every dtype,
structure and view, in NumPy's LAPACK dtype: integers and bool in float64,
float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
in complex64, complex128 as is.

## Parameters

* **a** (*matrix or array-like*): Square.
* **b** (*vector, matrix or array-like*): The right-hand side (its rows = `a`'s).

## Returns

* **vector or matrix**: X, of `b`'s kind.

## Raises

* **numpy.linalg.LinAlgError**: `a` is not square or is singular. (An inf or nan in `a` or `b` is not an error: it spreads through the elimination, and which elements of the result it reaches can differ from NumPy's, whose kernels skip different zero products.)
* **ValueError**: `b`'s rows differ from `a`'s.

## Examples

```python
import numpy as np
import pycauset as pc

A = pc.matrix(((4.0, 1.0), (2.0, 3.0)))
x = pc.solve(A, pc.vector((1.0, 0.0)))
np.testing.assert_allclose(np.asarray(A) @ np.asarray(x), [1.0, 0.0], atol=1e-12)
```

## See also

* [[docs/functions/pycauset.solve_triangular.md|pycauset.solve_triangular]]: a triangular system
* [[docs/functions/pycauset.lstsq.md|pycauset.lstsq]]: least squares
