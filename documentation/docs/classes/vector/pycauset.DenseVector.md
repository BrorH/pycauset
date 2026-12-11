# pycauset.DenseVector

```python
class pycauset.DenseVector(n, dtype="float64")
```

A vector of length `n` of any dtype (see the [[docs/classes/matrix/index.md|dtype table]]).
Prefer [[docs/functions/pycauset.vector.md|pycauset.vector]] (from data) or
[[docs/functions/pycauset.zeros.md|pycauset.zeros(n)]].

Element access, arithmetic, `fill`, `T` / `H`, `shape` and `dtype` are described in
[[docs/classes/vector/pycauset.VectorBase.md|VectorBase]].

## Example

```python
import pycauset as pc

v = pc.DenseVector(3, dtype="int64")
v[0] = 2**62                     # integers are exact
print(v[0], v.dtype)             # 4611686018427387904 int64
A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
print(A @ pc.vector([1.0, 1.0]))  # [3. 7.]
```

## See also

* [[docs/functions/pycauset.vector.md|pycauset.vector]], [[docs/functions/pycauset.zeros.md|zeros]]: the usual ways to make one
* [[docs/classes/vector/pycauset.VectorBase.md|VectorBase]]: indexing, arithmetic, views
* [[docs/classes/vector/pycauset.UnitVector.md|UnitVector]]: a basis vector, nothing stored
* [[guides/Vector Guide.md|Vector Guide]]
