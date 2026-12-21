---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.divide

```python
pycauset.divide(a, b, out=None)
```

The element-wise quotient `a / b` with NumPy's broadcasting (the `/` operator's function form).

Matrices, vectors, NumPy arrays and nested lists are accepted (array-likes are imported); one
operand may be a scalar. Shapes broadcast as NumPy's (equal or 1 per axis; a 1-D array or
vector is a row). The result keeps a structure when the operation does (two triangles: a
triangle).
Two integer or bool operands give the float that holds both: float32 for bool and 8 / 16-bit
integers, float64 for 32 / 64-bit (NumPy: float64 always). A NumPy integer scalar divisor
counts by its dtype (`int8 A / np.int8(3)` is float32); a Python `int` as 64-bit (float64).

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
print(pc.divide(A, 2))           # integers divide to float64, as in NumPy
# [ [0.5 1. ]
#   [1.5 2. ]]
print(pc.divide(A, 2).dtype)  # float64
```

## See also

* [[docs/functions/pycauset.add.md|pycauset.add]]: element-wise sum
* [[docs/functions/pycauset.subtract.md|pycauset.subtract]]: element-wise difference
* [[docs/functions/pycauset.multiply.md|pycauset.multiply]]: element-wise product
* [[guides/Differences from NumPy.md|Differences from NumPy]]
