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
import numpy as np
import pycauset as pc

a = pc.matrix(np.array([ [1, 2], [3, 4] ], dtype=np.int8))
b = pc.matrix(np.array([ [3, 3], [3, 3] ], dtype=np.int8))
expected = np.bitwise_xor(np.asarray(a), np.asarray(b))
np.testing.assert_array_equal(np.asarray(pc.bitwise_xor(a, b)), expected)
```

## See also

* [[docs/functions/pycauset.bitwise_not.md|pycauset.bitwise_not]]: NOT
