---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.eig

```python
pycauset.eig(a)
```

The eigenvalues and right eigenvectors of a general square matrix (NumPy's `linalg.eig`).

Every dtype, structure and view, computed in NumPy's result dtype: integers and bool in
float64, float16 / float32 in single precision, complex_float16 / complex_float32 in
complex64, complex128 as is. LAPACK `?geev`. Single-precision input is solved in single
precision (`sgeev` / `cgeev`); NumPy solves it in double and rounds the result, so its
float32 eigenvalues are about 100x closer to the exact ones (n = 300: relative error 5e-8
there, 4e-6 here). For those digits convert first: `pc.eig(a.astype("float64"))`
(`"complex128"` for complex64). For real input, complex-conjugate eigenvalue pairs have
complex-conjugate eigenvector columns, as NumPy. For symmetric or Hermitian input `eigh` is
faster and exact in structure. The result is kept with the matrix (a derived value) until it changes.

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
