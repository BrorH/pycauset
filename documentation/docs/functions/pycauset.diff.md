---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.diff

```python
pycauset.diff(a, n=1, axis=-1, prepend=None, append=None)
```

The n-th discrete difference along an axis (NumPy's `diff`): `a[..., 1:] - a[..., :-1]`.

As NumPy defines it: the engine's subtract of two windows of the operand (views, no copies;
one pass over each row tile, the second window's pages the first's), `n` times; bool uses
`!=`, as NumPy's. `prepend` / `append` are joined along the axis first (`concatenate`; a
scalar is repeated across the other axis). Integer results are exact, as `subtract`'s: the
dtype widens where a difference would leave NumPy's (uint8 `[0, 1]` reversed is int16 -1, not 255).

## Parameters

* **a** (*matrix, vector or array-like*): The operand.
* **n** (*int*): How many times to difference; 0 returns `a`.
* **axis** (*int*): `-1` / `1` along each row, `0` down each column (a vector's only axis is 0).
* **prepend** (*scalar, vector, matrix or array-like, optional*): Values joined before `a` along the axis (not when `n` is 0: `a` is returned as it is, as NumPy's).
* **append** (*scalar, vector, matrix or array-like, optional*): Values joined after `a` along the axis.

## Returns

* **matrix or vector**: One element shorter along the axis per difference (empty past its length).

## Raises

* **ValueError**: A negative `n`.
* **numpy.exceptions.AxisError**: An axis outside the operand's dimensions.

## Examples

```python
import numpy as np
import pycauset as pc

print(pc.diff(pc.vector([1, 4, 9, 16])))  # [3 5 7]
A = pc.matrix([ [1.0, 2.0, 4.0], [7.0, 11.0, 16.0] ])
np.testing.assert_array_equal(np.asarray(pc.diff(A, axis=0)), np.diff(np.asarray(A), axis=0))
np.testing.assert_array_equal(np.asarray(pc.diff(A, n=2)), np.diff(np.asarray(A), n=2))
```

## See also

* [[docs/functions/pycauset.subtract.md|pycauset.subtract]]: the element-wise difference
