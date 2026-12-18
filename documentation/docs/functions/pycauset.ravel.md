---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.ravel

```python
pycauset.ravel(a, order='C')
```

NumPy's `ravel`: the elements in C order (row after row) as a vector.

A matrix (any class and view) gives a new `DenseVector` of its dtype; a vector is returned as
it is (a transposed one as its 1-D view, no copy). Also the method `A.ravel()`;
`A.flatten()` always copies.

## Parameters

* **a** (*matrix, vector or array-like*): The values.
* **order** (*str*): "C" only.

## Returns

* **DenseVector or vector**: Of `a`'s dtype.

## Raises

* **ValueError**: Another `order`.

## Examples

```python
import pycauset as pc

print(pc.ravel(pc.matrix([ [1, 2], [3, 4] ])))  # [1 2 3 4]
```

## See also

* [[docs/functions/pycauset.reshape.md|pycauset.reshape]]: the elements in another shape
