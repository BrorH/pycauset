---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.asarray

```python
pycauset.asarray(a, dtype=None)
```

A PyCauset vector (1-D input) or matrix (2-D input), as NumPy's `asarray`.

A PyCauset object is returned as it is (no copy) unless another dtype is asked for; NumPy
arrays, lists and tuples are imported as `np.asarray` reads them (any byte order and
strides). Python ints therefore become int64, as in NumPy, where `matrix` / `vector` give
int32 (`pc.asarray([1, 2])` is int64, `pc.vector([1, 2])` int32); so do lists passed to
functions that import them this way (`matmul`, `materialize`, `norm`, ...).

## Parameters

* **a** (*array-like*): A PyCauset object, a NumPy array, or nested lists / tuples; 1-D or 2-D.
* **dtype** (*str, type or None*): The result's dtype (default: the input's).

## Returns

* **DenseVector or matrix**: By the input (a NumPy array of dtype bool gives a bit-packed matrix).

## Raises

* **ValueError**: Input that is not 1-D or 2-D.
* **TypeError**: A dtype PyCauset does not store.

## Examples

```python
import numpy as np
import pycauset as pc

M = pc.asarray(np.arange(6).reshape(2, 3))
assert type(M).__name__ == "DenseMatrix" and M.dtype == "int64"
assert pc.asarray(M) is M
```

## See also

* [[docs/functions/pycauset.array.md|pycauset.array]]: the general constructor, with placement keywords
* [[docs/functions/pycauset.matrix.md|pycauset.matrix]]: a matrix from 2-D data, or a block matrix from a grid
* [[docs/functions/pycauset.to_numpy.md|pycauset.to_numpy]]: a NumPy array with the same values
* [[guides/Numpy Integration.md|Numpy Integration]]
