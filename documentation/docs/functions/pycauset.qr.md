<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.qr

```python
pycauset.qr(a, mode='reduced')
```

The QR decomposition `a = Q R` (NumPy's `linalg.qr`), with NumPy's signs.

The same factorization as NumPy's (`?geqrf` + `?orgqr`), computed as the LQ of the transposed
buffer (`?gelqf` + `?orglq`). Every dtype, structure and view, in NumPy's LAPACK dtype:
integers and bool in float64,
float16 / float32 in float32, complex_float16 / complex_float32 in complex64, complex128 as is.

## Parameters

* **a** (*matrix or array-like*): Any shape (m x n; k = min(m, n)).
* **mode** (*str*): `'reduced'`: Q m x k, R k x n; `'complete'`: Q m x m, R m x n; `'r'`: R only. NumPy's `'raw'` is not offered.

## Returns

* **tuple or matrix**: `(Q, R)`, or R for `mode='r'`.

## Raises

* **ValueError**: Another mode.

## Examples

```python
import numpy as np
import pycauset as pc

a = np.array([ [1.0, 2.0], [3.0, 4.0] ])
Q, R = pc.qr(pc.matrix(a))
np.testing.assert_allclose(np.asarray(Q) @ np.asarray(R), a)
```

## See also

* [[docs/functions/pycauset.lu.md|pycauset.lu]]: the LU decomposition
