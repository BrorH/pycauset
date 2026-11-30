<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.matrix_power

```python
pycauset.matrix_power(a, n)
```

The integer power `a^n` of a square matrix (NumPy's `linalg.matrix_power`), by repeated squaring.

`n == 0` gives the identity of `a`'s shape and dtype, `n == 1` `a` itself (as NumPy), `n < 0`
the power of the inverse. A float or complex power is a tree of lazy products, so
`matrix_power(A, k) @ x` is k matrix-vector products.

## Parameters

* **a** (*matrix*): Square.
* **n** (*int*): The exponent.

## Returns

* **matrix**: `a^n` (integer powers are exact: the dtype widens instead of wrapping).

## Raises

* **numpy.linalg.LinAlgError**: Non-square `a`, or `n < 0` with a singular `a`.

## Examples

```python
import numpy as np
import pycauset as pc

A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
expected = np.linalg.matrix_power(np.asarray(A), 3)
np.testing.assert_allclose(np.asarray(pc.matrix_power(A, 3)), expected)
```

## See also

* [[docs/functions/pycauset.matmul.md|pycauset.matmul]]: one product
* [[docs/functions/pycauset.inv.md|pycauset.inv]]: the inverse
