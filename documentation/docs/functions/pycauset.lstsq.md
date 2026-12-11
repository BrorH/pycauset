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
import pycauset as pc

# fit y = c0 + c1 t through (0, 1), (1, 2), (2, 2)
A = pc.matrix([ [1.0, 0.0], [1.0, 1.0], [1.0, 2.0] ])
y = pc.vector([1.0, 2.0, 2.0])
# the intercept and the slope
print(pc.lstsq(A, y))  # [1.16666667 0.5       ]
```

## See also

* [[docs/functions/pycauset.solve.md|pycauset.solve]]: the solution of a @ x = b
* [[docs/functions/pycauset.pinv.md|pycauset.pinv]]: the Moore-Penrose pseudoinverse
* [[docs/functions/pycauset.qr.md|pycauset.qr]]: the QR decomposition
* [[docs/functions/pycauset.svd.md|pycauset.svd]]: the singular value decomposition
* [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
