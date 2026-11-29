# pycauset.sum

```python
pycauset.sum(x, axis=None) -> int | float | complex | vector
```

Return the sum of all elements in a vector or matrix, or of each row or column, like `numpy.sum`.

## Parameters

- `x`: A vector or matrix.
- `axis` (*int or None*): `None` sums everything; `0` sums each column, `1` (or `-1`) each row,
  as NumPy. For a vector, `0` is the whole sum.

## Returns

- With `axis=None`: an `int` for integer and bool inputs, exact (no wrap-around; `OverflowError`
  only beyond 128 bits; for a causal matrix `C` the number of relations, counted on the bits); a
  `float` for real float inputs, a `complex` for complex inputs.
- With an axis: a vector of NumPy's dtype: `int64` for signed integers and bool, `uint64` for
  unsigned, the input's own float or complex type otherwise. For a causal matrix,
  `pc.sum(C, axis=1)` counts each element's future and `axis=0` its past, from the bits. An
  integer sum beyond int64 raises `OverflowError` (NumPy wraps).

Notes:

- Views are respected: scaled views (`3 * A`, integer elements wrap first, as in NumPy),
  transposes, slices, conjugated views (`x.conj()` / `x.H`), and lazy closures
  (`pc.sum(C - C.T)` is computed from `C`'s bit count without writing anything out).
- Float sums are deterministic: same result for any thread count (fixed summation order).

## Exceptions

- Raises `TypeError` if `x` is not a `VectorBase` or `MatrixBase`.

## Examples

```python
import pycauset as pc
import numpy as np

v = pc.vector(np.array([1.0, 2.0, 3.0], dtype=np.float64), dtype="float64")
assert pc.sum(v) == 6.0
assert pc.sum(pc.vector([1, 2, 3])) == 6  # an int

z = pc.vector(np.array([1 + 2j, 3 - 4j], dtype=np.complex128), dtype="complex_float64")
assert pc.sum(z) == (1 + 2j) + (3 - 4j)
assert pc.sum(z.conj()) == np.conj(pc.sum(z))
```

## See also

- [[docs/functions/pycauset.norm.md|pycauset.norm]]
- [[docs/functions/pycauset.matrix.md|pycauset.matrix]]
- [[docs/functions/pycauset.vector.md|pycauset.vector]]
