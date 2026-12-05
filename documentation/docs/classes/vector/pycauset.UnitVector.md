# pycauset.UnitVector

```python
class pycauset.UnitVector(n, active_index, dtype="float64")
```

The standard basis vector `e_k` of length `n` (one at `active_index`, zero elsewhere), in any
dtype. Stores no elements and is read-only; `.copy()` and `.astype(dtype)` give a
`DenseVector`.

## Example

```python
import pycauset as pc

e = pc.UnitVector(4, 2)
assert e[2] == 1.0 and e[0] == 0.0 and e.active_index == 2
```
