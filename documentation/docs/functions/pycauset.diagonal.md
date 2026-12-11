---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.diagonal

```python
pycauset.diagonal(a, offset=0, axis1=0, axis2=1)
```

NumPy's `diagonal`: the elements `a[i, i + offset]` as a new vector of `a`'s dtype.

Every structure, dtype and view, in O(length) (a window of a structured matrix is written out
first). Differences from NumPy: the result is a copy (NumPy's is a read-only view). Also the
method `A.diagonal(offset)`.

## Parameters

* **a** (*matrix or array-like*): 2-D.
* **offset** (*int*): > 0 above the main diagonal, < 0 below; past the corner the result is empty.
* **axis1** (*int*): With `axis2`, which axes: `(1, 0)` reads the transpose, as in NumPy.
* **axis2** (*int*): See `axis1`.

## Returns

* **DenseVector**: Of `a`'s dtype.

## Raises

* **ValueError**: A vector, `axis1 == axis2`, or input that is not 2-D.
* **TypeError**: A BlockMatrix.

## Examples

```python
import pycauset as pc

A = pc.matrix([ [1, 2, 3], [4, 5, 6] ])
assert list(pc.diagonal(A)) == [1, 5] and list(A.diagonal(1)) == [2, 6]
```

## See also

* [[docs/functions/pycauset.diag.md|pycauset.diag]]: a diagonal matrix from a vector, or a matrix's diagonal
* [[docs/functions/pycauset.trace.md|pycauset.trace]]: the sum of the diagonal
* [[docs/functions/pycauset.sum.md|pycauset.sum]]: the sum of all elements, or along an axis
