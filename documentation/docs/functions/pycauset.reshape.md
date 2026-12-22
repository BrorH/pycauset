---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.reshape

```python
pycauset.reshape(a, shape=None, order='C', *, copy=None)
```

NumPy's `reshape`: `a`'s elements in C order (row after row) in a new shape, as a copy.

`shape` is an int or a tuple of one or two ints; one of them may be -1 (inferred). One
dimension gives a `DenseVector`, two a `DenseMatrix`, of `a`'s dtype, whatever `a`'s class and
view (read through the row reader; placed in RAM or on disk by size). Also the method
`A.reshape(shape)` and `A.reshape(rows, cols)`. Differences from NumPy: the result is always
a copy (NumPy's is a view when it can be); only `order="C"`; at most two dimensions.

## Parameters

* **a** (*matrix, vector or array-like*): The values.
* **shape** (*int or tuple of ints*): The new shape, with as many elements as `a`.
* **order** (*str*): "C" only.
* **copy** (*bool or None*): Accepted for NumPy's signature; the result is a copy in every case (False raises).

## Returns

* **DenseVector or DenseMatrix**: Of `a`'s dtype.

## Raises

* **ValueError**: A shape that does not hold `a`'s elements, two -1, more than two dimensions, another `order`, or `copy=False`.

## Examples

```python
import pycauset as pc

M = pc.matrix([ [1, 2, 3], [4, 5, 6] ])
print(pc.reshape(M, (3, 2)))
# [ [1 2]
#   [3 4]
#   [5 6] ]
print(M.reshape(-1))  # [1 2 3 4 5 6]
```

## See also

* [[docs/functions/pycauset.ravel.md|pycauset.ravel]]: the elements as a vector
* [[docs/functions/pycauset.concatenate.md|pycauset.concatenate]]: join matrices into a block matrix
