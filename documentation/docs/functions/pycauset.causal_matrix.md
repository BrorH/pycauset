---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.causal_matrix

```python
pycauset.causal_matrix(source, populate=True, *, seed=None)
```

A causal matrix: a strictly upper triangular `TriangularMatrix` of dtype bool (bit-packed).

## Parameters

* **source** (*int or 2-D data*): A size `n`, or square data (a PyCauset matrix, a NumPy array, nested lists) whose strict upper triangle is the relation (non-zero is related). Data is checked in the engine: a warning names values other than 0 / 1 and non-zero values on or below the diagonal (dropped).
* **populate** (*bool*): With a size: True fills each relation with probability 0.5, False leaves the matrix empty. Ignored for data. The random fill is not transitively closed, so it is not a partial order (`pc.causet(matrix=...)` refuses it): for a random causal set use `pc.causet(n)` (sprinkling) or `pycauset.synthetic.transitive_percolation`.
* **seed** (*int, str or None*): The random fill's seed (with a size and `populate=True`): an integer 0 .. 2**64 - 1, or a string, hashed to one as `causet` does.

## Returns

* **TriangularMatrix**: Of dtype bool, strictly upper triangular.

## Raises

* **TypeError**: `seed` with data or with `populate=False`, a seed not an integer or a string, or a size that is not an integer.
* **ValueError**: An integer seed outside 0 .. 2**64 - 1, a negative size, or data that is not a square 2-D array.

## Examples

```python
import pycauset as pc

C = pc.causal_matrix(1000, seed=1)
E = pc.causal_matrix(1000, populate=False)
D = pc.causal_matrix([ [0, 1, 1], [0, 0, 1], [0, 0, 0] ])
assert D[0, 2] and not D[2, 0]
```

## See also

* [[docs/functions/pycauset.causet.md|pycauset.causet]]: a causal set (sprinkled, with coordinates)
