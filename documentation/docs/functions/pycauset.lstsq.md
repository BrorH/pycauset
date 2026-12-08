---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.lstsq

```python
pycauset.lstsq(a, b)
```

The least-squares solution x minimizing `||a @ x - b||` (NumPy's `lstsq(a, b)[0]`).

NumPy's algorithm: `?gelsd` with NumPy's default cutoff (singular values at or below
`eps * max(m, n) * max(s)` count as zero), so a rank-deficient `a` gives the minimum-norm
solution. Integers compute in float64, single precision stays single. Any shape, structure and
view. Difference from NumPy: only x is returned (NumPy returns it with the residuals, the rank
and the singular values).

## Parameters

* **a** (*matrix or array-like*): m x n.
* **b** (*vector, matrix or array-like*): m rows.

## Returns

* **vector or matrix**: x (n rows), of `b`'s kind.

## Examples

```python
import numpy as np
import pycauset as pc

a = np.array([ [1.0, 0.0], [1.0, 1.0], [1.0, 2.0] ])
b = np.array([1.0, 2.0, 2.0])
x = pc.lstsq(pc.matrix(a), pc.vector(b))
np.testing.assert_allclose(np.asarray(x), np.linalg.lstsq(a, b, rcond=None)[0])
```

## See also

* [[docs/functions/pycauset.solve.md|pycauset.solve]]: a square system
* [[docs/functions/pycauset.pinv.md|pycauset.pinv]]: the pseudoinverse
