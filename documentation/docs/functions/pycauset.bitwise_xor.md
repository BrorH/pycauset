---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.bitwise_xor

```python
pycauset.bitwise_xor(a, b)
```

Element-wise XOR: `a ^ b`.

For dtype bool and the integer dtypes; float and complex operands raise `TypeError`, as NumPy.
Every structure and view; shapes broadcast as NumPy's (a vector is a row). A scalar operand
follows NumPy 2: a Python bool or int takes the other operand's dtype and must fit it
(`OverflowError` otherwise; a Python int with a bool operand gives int64); a NumPy scalar
brings its dtype. dtypes promote as NumPy's (`int8` with `uint8` is `int16`). Structured as `bitwise_or`.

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
print(pc.bitwise_xor(a, b))      # a ^ b
# [ [0 1]
#   [1 0]]
print(pc.bitwise_xor(pc.matrix([ [12, 10] ]), 6))  # [ [10 12]]
```

## See also

* [[docs/functions/pycauset.bitwise_and.md|pycauset.bitwise_and]]: element-wise AND
* [[docs/functions/pycauset.bitwise_or.md|pycauset.bitwise_or]]: element-wise OR
* [[docs/functions/pycauset.bitwise_xnor.md|pycauset.bitwise_xnor]]: element-wise XNOR
* [[docs/functions/pycauset.bitwise_not.md|pycauset.bitwise_not]]: element-wise NOT
