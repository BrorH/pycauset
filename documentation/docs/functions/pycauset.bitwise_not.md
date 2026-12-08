---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.bitwise_not

```python
pycauset.bitwise_not(a)
```

Element-wise NOT (NumPy's `invert`, the `~` operator): logical for bool, two's complement for integers.

Float and complex operands raise `TypeError`. Every structure and view. The complement of a
symmetric matrix is symmetric; every other result is dense (the zeros of
a triangle become True or -1).

## Parameters

* **a** (*matrix or vector*): Of dtype bool or an integer dtype.

## Returns

* **matrix or vector**: Of `a`'s dtype.

## Raises

* **TypeError**: A float or complex operand.

## Examples

```python
import numpy as np
import pycauset as pc

C = pc.causal_matrix(np.triu(np.ones((3, 3), bool), 1))
np.testing.assert_array_equal(np.asarray(pc.bitwise_not(C)), np.invert(np.asarray(C)))
```

## See also

* [[docs/functions/pycauset.invert.md|pycauset.invert]]: NumPy's name
* [[docs/functions/pycauset.bitwise_and.md|pycauset.bitwise_and]]: AND
