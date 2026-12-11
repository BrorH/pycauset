---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.svdvals

```python
pycauset.svdvals(a)
```

The singular values of a matrix, descending (the S of `svd`, without U and Vh).

## Parameters

* **a** (*matrix or array-like*): Any shape.

## Returns

* **DenseVector**: Real, descending.

## Raises

* **numpy.linalg.LinAlgError**: An infinite or nan element ("SVD did not converge").

## Examples

```python
import pycauset as pc

assert list(pc.svdvals(pc.matrix([ [1.0, 0.0], [0.0, 2.0] ]))) == [2.0, 1.0]
```

## See also

* [[docs/functions/pycauset.svd.md|pycauset.svd]]: the singular value decomposition
* [[docs/functions/pycauset.norm.md|pycauset.norm]]: vector and matrix norms
* [[docs/functions/pycauset.cond.md|pycauset.cond]]: the condition number
* [[docs/functions/pycauset.matrix_rank.md|pycauset.matrix_rank]]: the numerical rank
