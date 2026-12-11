---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.bitwise_nor

```python
pycauset.bitwise_nor(a, b)
```

Element-wise NOR: `~(a | b)` (no NumPy equivalent).

For dtype bool and the integer dtypes; float and complex operands raise `TypeError`, as NumPy.
Every structure and view; shapes broadcast as NumPy's (a vector is a row). A scalar operand
follows NumPy 2: a Python bool or int takes the other operand's dtype and must fit it
(`OverflowError` otherwise; a Python int with a bool operand gives int64); a NumPy scalar
brings its dtype. dtypes promote as NumPy's (`int8` with `uint8` is `int16`). The result is dense.

## Parameters

* **a** (*matrix, vector, array-like or scalar*): The left operand (at least one is not a scalar).
* **b** (*matrix, vector, array-like or scalar*): The right operand.

## Returns

* **matrix or vector**: Of the promoted dtype.

## Raises

* **TypeError**: A float or complex operand.

## Examples

```python
import pycauset as pc

a = pc.matrix([ [True, True], [False, False] ])
b = pc.matrix([ [True, False], [True, False] ])
print(pc.bitwise_nor(a, b))      # ~(a | b), one pass
# [ [0 0]
#   [0 1]]
print(pc.bitwise_nor(pc.matrix([ [12, 10] ]), 6))  # [ [-15 -15]]
```

## See also

* [[docs/functions/pycauset.bitwise_or.md|pycauset.bitwise_or]]: element-wise OR
* [[docs/functions/pycauset.bitwise_nand.md|pycauset.bitwise_nand]]: element-wise NAND
* [[docs/functions/pycauset.bitwise_xnor.md|pycauset.bitwise_xnor]]: element-wise XNOR
* [[docs/functions/pycauset.bitwise_not.md|pycauset.bitwise_not]]: element-wise NOT
