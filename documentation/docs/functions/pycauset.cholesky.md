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

As NumPy's `linalg.cholesky`: only the lower triangle is read; L is dense, in the LAPACK dtype.
Every dtype, structure and view, in NumPy's LAPACK dtype: integers and bool in float64,
float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
in complex64, complex128 as is. LAPACK `?potrf`.

## Parameters

* **a** (*matrix or array-like*): Square.

## Returns

* **DenseMatrix**: L, lower triangular.

## Raises

* **numpy.linalg.LinAlgError**: Not positive definite, or not square.

## Examples

```python
import numpy as np
import pycauset as pc

a = np.array([ [4.0, 2.0], [2.0, 3.0] ])
L = np.asarray(pc.cholesky(pc.matrix(a)))
np.testing.assert_allclose(L @ L.T, a)
```

## See also

* [[docs/functions/pycauset.eigh.md|pycauset.eigh]]: symmetric eigenproblems
