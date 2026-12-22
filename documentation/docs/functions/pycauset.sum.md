---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.sum

```python
pycauset.sum(x, axis=None, keepdims=False)
```

The sum of all elements, or of each row or column (NumPy's `sum`). Also the method `x.sum(axis)`.

Every structure and view is read in place (a causal matrix's sum is its bit count; `C - C.T` is
summed from C's bits). Float sums are deterministic: the same for any thread count.

## Parameters

* **x** (*vector, matrix or array-like*): The operand.
* **axis** (*int or None*): `None` sums everything; `0` each column, `1` (or `-1`) each row. For a vector, `0` is the whole sum.
* **keepdims** (*bool*): With an axis: the sums as a 1 x n (axis 0) or n x 1 (axis 1) matrix.

## Returns

* **int, float, complex or DenseVector**: With `axis=None`: an exact `int` for integer and bool input (`OverflowError` only beyond 128 bits), `float` for real, `complex` for complex (summed in double precision and not rounded to a float16 / float32 input's dtype: float16 `[60000, 60000]` sums to 120000.0 where NumPy's float16 sum is inf; `mean` likewise). With an axis: a vector of NumPy's dtype (int64 for signed integers and bool, or uint64 when a non-negative sum passes int64, exact; uint64 for unsigned, the input's float or complex type otherwise); an integer sum beyond 64 bits raises `OverflowError` (NumPy wraps).

## Raises

* **TypeError**: A non-integer axis.
* **numpy.exceptions.AxisError**: An axis out of range.

## Examples

```python
import pycauset as pc

A = pc.matrix([ [1, 2], [3, 4] ])
# every element
print(pc.sum(A))  # 10
# each column
print(pc.sum(A, axis=0))  # [4 6]
# each row (the method)
print(A.sum(axis=1))  # [3 7]
C = pc.spacetime.MinkowskiDiamond(2).sprinkle(1000, seed=1).C
# the number of relations of a causal set
print(pc.sum(C))  # 248886
```

## See also

* [[docs/functions/pycauset.max.md|pycauset.max]]: the largest element
* [[docs/functions/pycauset.min.md|pycauset.min]]: the smallest element
* [[docs/functions/pycauset.trace.md|pycauset.trace]]: the sum of the diagonal
* [[docs/functions/pycauset.norm.md|pycauset.norm]]: vector and matrix norms
