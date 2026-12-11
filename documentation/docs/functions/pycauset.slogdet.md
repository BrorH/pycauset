---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.slogdet

```python
pycauset.slogdet(a)
```

The sign and log of the absolute determinant (NumPy's `linalg.slogdet`), from the LU pivots.

It does not overflow where `determinant` would. Every dtype, structure and view, in NumPy's
LAPACK dtype: integers and bool in float64,
float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
in complex64, complex128 as is.

## Parameters

* **a** (*matrix or array-like*): Square.

## Returns

* **tuple**: `(sign, logabsdet)`: `sign` is -1.0, 0.0 or 1.0 for real matrices, a complex number of modulus 1 for complex ones; `logabsdet` is `log(abs(det(a)))`, `-inf` when singular.

## Raises

* **numpy.linalg.LinAlgError**: Not square.

## Examples

```python
import pycauset as pc

sign, logdet = pc.slogdet(pc.matrix([ [1.0, 2.0], [3.0, 4.0] ]))
# det = -2: sign -1, log 2
print(sign, logdet)  # -1.0 0.6931471805599455
big = pc.diag([10.0] * 400)      # det = 10^400 overflows a float
print(pc.det(big), pc.slogdet(big))  # inf (1.0, 921.0340371976151)
```

## See also

* [[docs/functions/pycauset.det.md|pycauset.det]]: the determinant
* [[docs/functions/pycauset.lu.md|pycauset.lu]]: the LU decomposition with pivoting
