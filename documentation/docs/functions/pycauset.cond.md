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

## Examples

```python
import pycauset as pc

assert pc.cond(pc.matrix([ [2.0, 0.0], [0.0, 1.0] ])) == 2.0
```

## See also

* [[docs/functions/pycauset.norm.md|pycauset.norm]]: the norms
* [[docs/functions/pycauset.svdvals.md|pycauset.svdvals]]: the singular values
