# pycauset.DenseMatrix

```python
class pycauset.DenseMatrix(rows, cols=None, dtype="float64")
```

A matrix that stores every element. Supports all dtypes. Prefer
[[docs/functions/pycauset.matrix.md|pycauset.matrix]] (from data) or
[[docs/functions/pycauset.zeros.md|pycauset.zeros]] (by shape).

## Parameters

* **rows**, **cols** (*int*): shape; `cols` defaults to `rows`.
* **dtype** (*str*): see the [[docs/classes/matrix/index.md|dtype table]].

## Methods

Everything in [[docs/classes/matrix/pycauset.MatrixBase.md|MatrixBase]], plus:

* `set_identity()`: ones on the diagonal, zeros elsewhere (square matrices, not `bool`:
  `ValueError` / `TypeError` otherwise).
* `DenseMatrix.random(rows, cols=None, p=0.5, seed=None)`: a random 0/1 matrix (dtype `bool`,
  one bit per entry), each entry 1 with probability `p`: a random graph or relation to test
  with. For random numbers, build them in NumPy and pass them to
  [[docs/functions/pycauset.matrix.md|pycauset.matrix]].

## Example

```pycon
>>> import pycauset as pc
>>> A = pc.DenseMatrix(2, 3, dtype="uint8")
>>> A[1, 2] = 255
>>> A
DenseMatrix([[  0,   0,   0],
             [  0,   0, 255]], dtype=uint8)
>>> B = pc.DenseMatrix(2, 2)
>>> B.set_identity()
>>> B
DenseMatrix([[1., 0.],
             [0., 1.]], dtype=float64)
>>> pc.DenseMatrix.random(3, 3, p=0.5, seed=1)
DenseMatrix([[1, 1, 1],
             [1, 1, 0],
             [1, 1, 0]], dtype=bool)
```

## See also

* [[docs/functions/pycauset.matrix.md|pycauset.matrix]], [[docs/functions/pycauset.zeros.md|zeros]], [[docs/functions/pycauset.empty.md|empty]]: the usual ways to make one
* [[docs/classes/matrix/pycauset.MatrixBase.md|MatrixBase]]: attributes, indexing and operators
* [[docs/classes/matrix/index.md|Matrix classes]]: the structured classes, which store less
* [[guides/Matrix Guide.md|Matrix Guide]]
