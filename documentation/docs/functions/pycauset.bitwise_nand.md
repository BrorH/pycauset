---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.bitwise_nand

```python
pycauset.bitwise_nand(a, b)
```

Element-wise NAND: `~(a & b)` (no NumPy equivalent).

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
print(pc.bitwise_nand(a, b))     # ~(a & b), one pass
# [ [0 1]
#   [1 1]]
# integers: two's complement
print(pc.bitwise_nand(pc.matrix([ [12, 10] ]), 6))  # [ [-5 -3]]
```

## See also

* [[docs/functions/pycauset.bitwise_and.md|pycauset.bitwise_and]]: element-wise AND
* [[docs/functions/pycauset.bitwise_nor.md|pycauset.bitwise_nor]]: element-wise NOR
* [[docs/functions/pycauset.bitwise_xnor.md|pycauset.bitwise_xnor]]: element-wise XNOR
* [[docs/functions/pycauset.bitwise_not.md|pycauset.bitwise_not]]: element-wise NOT
