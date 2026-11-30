<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.eig

```python
pycauset.eig(a)
```

The eigenvalues and right eigenvectors of a general square matrix (NumPy's `linalg.eig`).

Every dtype, structure and view, in NumPy's LAPACK dtype: integers and bool in float64,
float16 / float32 in float32, complex_float16 / complex_float32 in complex64, complex128 as
is. LAPACK `?geev`. For real input, complex-conjugate eigenvalue pairs have complex-
conjugate
eigenvector columns, as NumPy. For symmetric or Hermitian input `eigh` is faster and exact in
structure. The result is kept with the matrix (a derived value) until it changes.

## Parameters

* **a** (*matrix or array-like*): Square.

## Returns

* **tuple**: `(w, v)`: `w` the complex eigenvalues (complex64 or complex128) in LAPACK's order, `v` a complex matrix whose columns are the normalised right eigenvectors.

## Raises

* **numpy.linalg.LinAlgError**: Not square.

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
