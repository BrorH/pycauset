---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.subtract

```python
pycauset.subtract(a, b, out=None)
```

The element-wise difference `a - b` with NumPy's broadcasting (the `-` operator's function form).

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

C = pc.causal_matrix([ [0, 1, 1], [0, 0, 1], [0, 0, 0] ])
D = pc.subtract(C, C.T)          # C - C.T: +1 above the diagonal, -1 below
print(D)
# [ [ 0  1  1]
#   [-1  0  1]
#   [-1 -1  0]]
# bool - bool is int8 here (NumPy refuses bool subtraction)
print(D.dtype)  # int8
```

## See also

* [[docs/functions/pycauset.add.md|pycauset.add]]: element-wise sum
* [[docs/functions/pycauset.multiply.md|pycauset.multiply]]: element-wise product
* [[docs/functions/pycauset.divide.md|pycauset.divide]]: element-wise quotient
* [[guides/Differences from NumPy.md|Differences from NumPy]]
