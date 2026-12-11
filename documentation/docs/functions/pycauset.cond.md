---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.cond

```python
pycauset.cond(a, p=None)
```

The condition number (NumPy's `linalg.cond`).

## Parameters

* **a** (*matrix or array-like*): The matrix (square unless p is None or 2 / -2).
* **p** (*None, int, float or str*): `None` or `2`: the largest over the smallest singular value; `-2` the inverse ratio; `1`, `-1`, `inf`, `-inf`, `'fro'`, `'nuc'`: `norm(a, p) * norm(inv(a), p)`.

## Returns

* **float**: `inf` for a singular matrix, as NumPy.

## Raises

* **numpy.linalg.LinAlgError**: An inf or nan element with p None / 2 / -2 ("SVD did not converge", as every SVD-based function: NumPy's result there depends on the platform); `p` other than None / 2 / -2 on a non-square matrix.
* **ValueError**: A `p` NumPy does not define (`3`).

## Examples

```python
import pycauset as pc

print(pc.cond(pc.matrix([ [2.0, 0.0], [0.0, 1.0] ])))  # 2.0
# nearly singular: large
print(pc.cond(pc.matrix([ [1.0, 1.0], [1.0, 1.0001] ])))  # 40002.00007491187
```

## See also

* [[docs/functions/pycauset.norm.md|pycauset.norm]]: vector and matrix norms
* [[docs/functions/pycauset.svdvals.md|pycauset.svdvals]]: the singular values only
* [[docs/functions/pycauset.matrix_rank.md|pycauset.matrix_rank]]: the numerical rank
* [[docs/functions/pycauset.inv.md|pycauset.inv]]: the matrix inverse
