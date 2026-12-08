<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.qr

```python
pycauset.qr(a, mode='reduced')
```

The QR decomposition `a = Q R` (NumPy's `linalg.qr`).

The same factorization as NumPy's (`?geqrf` + `?orgqr`), computed as the LQ of the transposed
buffer (`?gelqf` + `?orglq`). R's diagonal is real. For real input of full rank Q and R are
NumPy's, signs included; past a pivot that is 0 to rounding (a rank-deficient matrix, about
one in 400 small integer matrices) a row of R and the matching column of Q can be -1 times
NumPy's, as either is a factorization. For complex input a row of R, with the matching column of Q, can be -1 times
NumPy's: where that diagonal entry is real to rounding (the last row of many 2 x 2 Hermitian
matrices), LAPACK reflects it only if its imaginary part is not exactly 0, and the two routes
round differently. `Q @ R` is `a` either way. Every dtype, structure and view, in NumPy's LAPACK dtype:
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
