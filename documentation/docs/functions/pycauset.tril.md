---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.tril

```python
pycauset.tril(m, k=0)
```

NumPy's `tril`: the elements on and below the `k`-th diagonal, zero above.

A square matrix with `k = 0` (or `k = -1`) gives a `TriangularMatrix` held transposed (lower,
with its diagonal or strictly). Other `k` and rectangular matrices give a `DenseMatrix`.
Every class, dtype and view.

## Parameters

* **m** (*matrix or array-like*): 2-D.
* **k** (*int*): The diagonal: 0 the main one, > 0 above it, < 0 below it.

## Returns

* **TriangularMatrix or DenseMatrix**: Of `m`'s dtype.

## Raises

* **ValueError**: A 1-D input.

## Examples

```python
import pycauset as pc

A = pc.matrix([ [1, 2], [3, 4] ])
print(pc.tril(A))
# [ [1 0]
#   [3 4] ]
```

## See also

* [[docs/functions/pycauset.triu.md|pycauset.triu]]: the upper triangle
* [[docs/functions/pycauset.tri.md|pycauset.tri]]: a triangle of ones
