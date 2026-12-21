---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.multiply

```python
pycauset.multiply(a, b, out=None)
```

The element-wise product `a * b` with NumPy's broadcasting (the `*` operator's function form).

Matrices, vectors, NumPy arrays and nested lists are accepted (array-likes are imported); one
operand may be a scalar. Shapes broadcast as NumPy's (equal or 1 per axis; a 1-D array or
vector is a row). The result keeps a structure when the operation does (two triangles: a
triangle).
Integer results are exact: the dtype widens when the operands' values could leave NumPy's
result dtype (no wrapping; past 64 bits `OverflowError`; DType System §5.1). Bool operands
count in int8 for `+` / `-` (NumPy keeps bool); `bool * bool` stays bool.

## Parameters

* **a** (*matrix, vector, array-like or scalar*): The left operand.
* **b** (*matrix, vector, array-like or scalar*): The right operand.
* **out** (*matrix or vector, optional*): Where the result is written: a PyCauset object of exactly the result's class, dtype and shape (TypeError / ValueError otherwise; no casting; `A += x` is `add(A, x, out=A)`). Returned.

## Returns

* **matrix or vector**: Of the broadcast shape.

## Raises

* **TypeError**: Two scalars, or an operand of no supported kind.
* **ValueError**: Shapes that do not broadcast.

## Examples

```python
import pycauset as pc

A = pc.matrix([ [1, 2], [3, 4] ])
print(pc.multiply(A, A))         # element by element, not the matrix product
# [ [ 1  4]
#   [ 9 16]]
print(A @ A)                     # the matrix product, for comparison
# [ [ 7 10]
#   [15 22]]
S = pc.symmetric([ [1.0, 2.0], [2.0, 3.0] ])
# the structure is kept
print(type(pc.multiply(S, S)).__name__)  # SymmetricMatrix
```

## See also

* [[docs/functions/pycauset.add.md|pycauset.add]]: element-wise sum
* [[docs/functions/pycauset.subtract.md|pycauset.subtract]]: element-wise difference
* [[docs/functions/pycauset.divide.md|pycauset.divide]]: element-wise quotient
* [[docs/functions/pycauset.matmul.md|pycauset.matmul]]: the matrix product, not element-wise
* [[guides/Differences from NumPy.md|Differences from NumPy]]
