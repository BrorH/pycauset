---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.invert

```python
pycauset.invert(a)
```

Element-wise NOT (NumPy's `invert`, the `~` operator): logical for bool, two's complement for integers.

Float and complex operands raise `TypeError`. Every structure and view. The same function as
`bitwise_not`. The matrix inverse is `inv` (NumPy's `linalg.inv`).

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
np.testing.assert_array_equal(np.asarray(pc.invert(C)), np.invert(np.asarray(C)))
```

## See also

* [[docs/functions/pycauset.bitwise_not.md|pycauset.bitwise_not]]: element-wise NOT
* [[docs/functions/pycauset.bitwise_and.md|pycauset.bitwise_and]]: element-wise AND
* [[docs/functions/pycauset.inv.md|pycauset.inv]]: the matrix inverse (not element-wise)
