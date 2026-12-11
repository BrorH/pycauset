---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.matrix_power

```python
pycauset.matrix_power(a, n)
```

The integer power `a^n` of a square matrix (NumPy's `linalg.matrix_power`), by repeated squaring.

`n == 0` gives the identity of `a`'s shape and dtype, `n == 1` `a` itself (as NumPy), `n < 0`
the power of the inverse. A float or complex power is a tree of lazy products, so
`matrix_power(A, k) @ x` is k matrix-vector products.

## Parameters

* **a** (*matrix*): Square.
* **n** (*int*): The exponent.

## Returns

* **matrix**: `a^n` (integer powers are exact: the dtype widens instead of wrapping).

## Raises

* **TypeError**: `n` is not an integer (NumPy's message, "exponent must be an integer").
* **numpy.linalg.LinAlgError**: Non-square `a`, or `n < 0` with a singular `a`.
* **OverflowError**: An integer entry of `a^n` does not fit int64 (uint64 for an unsigned `a`, and for a non-negative `a` such as a causal matrix, whose powers are non-negative: such a result passing int64 is uint64, as Value Bounds says). For an `a` with negative entries, also an entry of an intermediate power that does not fit.

## Notes

Integer powers are squared through matmul, whose products are exact (DType System §5.1).
When an intermediate square of a non-negative integer or bool `a` (a causal matrix) passes
64 bits, the power is computed again with every intermediate power capped at 64 bits, so
the result is exact wherever it fits, even when an intermediate power does not: `C^68` of a
70-element chain is at most 68 although `C^32` passes 2^64. Its dtype is then the smallest
integer dtype that holds the result's values (no narrower than NumPy's matmul dtype); the
result is dense, or a `TriangularMatrix` for an upper triangular `a`. That route is 2-3x
slower than squaring, so it runs only when squaring overflows.

## Examples

```python
import numpy as np
import pycauset as pc
from pycauset import synthetic

A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
expected = np.linalg.matrix_power(np.asarray(A), 3)
np.testing.assert_allclose(np.asarray(pc.matrix_power(A, 3)), expected)
C = synthetic.chain(70).C                    # a 70-element chain: C^32 passes 2^64
assert pc.matrix_power(C, 68).max() == 68    # the paths of 68 steps
```

## See also

* [[docs/functions/pycauset.matmul.md|pycauset.matmul]]: the matrix product
* [[docs/functions/pycauset.inv.md|pycauset.inv]]: the matrix inverse
* [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
