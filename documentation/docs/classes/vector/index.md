# Vectors

A vector is a one-dimensional PyCauset object with shape `(n,)`, of any dtype, in RAM or in a
file like a matrix. As in NumPy, `v.T` is `v` (a row is `v.reshape(1, -1)`), and `A @ v` is a vector.

* **[[docs/functions/pycauset.vector.md|pycauset.vector]]**: build a vector from data.
* **[[docs/classes/vector/pycauset.VectorBase.md|pycauset.VectorBase]]**: methods common to all vectors.
* **[[docs/classes/vector/pycauset.DenseVector.md|pycauset.DenseVector]]**: a vector of any dtype.
* **[[docs/classes/vector/pycauset.UnitVector.md|pycauset.UnitVector]]**: a standard basis vector.

```python
import pycauset as pc

v = pc.vector([1.0, 2.0, 3.0])
print(type(v).__name__, v.shape, v.T.shape)   # DenseVector (3,) (3,)
print(pc.dot(v, v), pc.norm(v) ** 2)          # 14.0 14.0
```

## See also

* [[docs/classes/matrix/index.md|Matrix classes]]
* [[docs/functions/pycauset.dot.md|pycauset.dot]], [[docs/functions/pycauset.vecdot.md|vecdot]], [[docs/functions/pycauset.outer.md|outer]]
* [[guides/Vector Guide.md|Vector Guide]]
