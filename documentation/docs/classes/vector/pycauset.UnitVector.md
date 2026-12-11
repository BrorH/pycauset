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
print(e, e.active_index)          # [0. 0. 1. 0.] 2
A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
print(A @ pc.UnitVector(2, 1))    # the second column: [2. 4.]
print(type(e.copy()).__name__)    # DenseVector
```

## See also

* [[docs/classes/matrix/pycauset.IdentityMatrix.md|IdentityMatrix]]: its columns are unit vectors
* [[docs/classes/vector/pycauset.DenseVector.md|DenseVector]]
* [[docs/classes/vector/pycauset.VectorBase.md|VectorBase]]
