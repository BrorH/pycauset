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
in complex64, complex128 as is.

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
import numpy as np
import pycauset as pc

a = np.arange(6.0).reshape(2, 3)
U, S, Vh = pc.svd(pc.matrix(a), full_matrices=False)
np.testing.assert_allclose(np.asarray(U) @ np.diag(np.asarray(S)) @ np.asarray(Vh), a, atol=1e-12)
```

## See also

* [[docs/functions/pycauset.svdvals.md|pycauset.svdvals]]: the singular values only
* [[docs/functions/pycauset.pinv.md|pycauset.pinv]]: the pseudoinverse
