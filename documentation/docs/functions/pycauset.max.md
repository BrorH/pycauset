# pycauset.max

```python
pycauset.max(a)      # also A.max(); np.max(A) calls it
```

NumPy's `max`: the largest element of a matrix or vector. Exact for every dtype: an `int` for
integer dtypes (uint64 and int64 beyond 2^53 included), a `bool` for bool, a `float` for real
floats, a `complex` in NumPy's lexicographic order (real part, then imaginary part). As in NumPy,
the result is nan if any element is nan, a structured class's implicit zeros count (the maximum of
a negative triangular matrix is 0), and an empty input raises `ValueError`.

Every structure and view is read in place (a causal matrix from its popcount, a diagonal matrix
from its diagonal). The answer is kept with the object until it changes and saved with it; it is
also what [[docs/classes/matrix/pycauset.MatrixBase.md|value_bounds]] reports.

Only `axis=None` (the whole array) is supported; `axis`, `out`, `keepdims`, `initial` and `where`
raise `TypeError` when given.

## Example

```python
import pycauset as pc

A = pc.matrix([[1, -7], [3, 2]])
assert pc.max(A) == 3 and A.min() == -7
assert A.value_bounds == (-7, 3)
```

## See also

* [[docs/functions/pycauset.min.md|pycauset.min]]
* [[docs/functions/pycauset.sum.md|pycauset.sum]]
