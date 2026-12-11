---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.lu

```python
pycauset.lu(a)
```

The LU decomposition with partial pivoting, `a = P L U` (SciPy's `linalg.lu`; NumPy has none).

A singular matrix still factors (U has a zero on its diagonal). Every dtype, structure and
view, in NumPy's LAPACK dtype: integers and bool in float64,
float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
in complex64, complex128 as is.
The factorization of LAPACK `?getrf` (a recursive LU on OpenBLAS products).

## Parameters

* **a** (*matrix or array-like*): m x n (k = min(m, n)).

## Returns

* **tuple**: `(P, L, U)`: P the m x m permutation (real dtype), L m x k unit lower triangular, U k x n upper triangular.

## Examples

```python
import numpy as np
import pycauset as pc

a = np.array([ [1.0, 2.0], [3.0, 4.0] ])
P, L, U = pc.lu(pc.matrix(a))
np.testing.assert_allclose(np.asarray(P) @ np.asarray(L) @ np.asarray(U), a)
```

## See also

* [[docs/functions/pycauset.solve.md|pycauset.solve]]: a linear system
* [[docs/functions/pycauset.qr.md|pycauset.qr]]: the QR decomposition
