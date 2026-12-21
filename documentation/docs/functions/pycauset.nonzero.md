---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.nonzero

```python
pycauset.nonzero(a)
```

The indices of the non-zero elements (NumPy's `nonzero`). Also the method `A.nonzero()`.

A tuple of int64 vectors, one per dimension: `(rows, cols)` for a matrix, `(positions,)` for a
vector, in row-major order (NumPy's). A bool matrix of any class or view (a causal matrix, its
transpose, a window, `A > 0`) is read as its bits; any other dtype as `!= 0` of its values
(nan is non-zero, -0.0 zero), without a temporary mask. The vectors are engine objects:
file-backed when large, as any result.

## Parameters

* **a** (*matrix, vector or array-like*): The operand.

## Returns

* **tuple of DenseVector**: int64 index vectors, as many as `a` has dimensions (a transposed vector is a (1, n) row: two).

## Examples

```python
import pycauset as pc

A = pc.matrix([ [0, 2], [3, 0] ])
rows, cols = pc.nonzero(A)
print(rows, cols)  # [0 1] [1 0]
C = pc.spacetime.MinkowskiDiamond(2).sprinkle(100, seed=1).C
i, j = C.nonzero()
assert len(i) == pc.sum(C)
```

## See also

* [[docs/functions/pycauset.argwhere.md|pycauset.argwhere]]: the same positions as an n x 2 matrix
* [[docs/functions/pycauset.flatnonzero.md|pycauset.flatnonzero]]: the same positions as flat indices
* [[docs/functions/pycauset.where.md|pycauset.where]]: with one argument, nonzero
