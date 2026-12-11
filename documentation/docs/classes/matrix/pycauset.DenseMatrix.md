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
* `DenseMatrix.random(rows, cols=None, p=0.5, seed=None)`: a `bool` matrix whose entries
  are 1 with probability `p`.

## Example

```python
import pycauset as pc

A = pc.DenseMatrix(2, 3, dtype="uint8")   # zeros
A[1, 2] = 255
print(A)
# [ [  0   0   0]
#   [  0   0 255]]
print(A.dtype, A.shape)                   # uint8 (2, 3)

R = pc.DenseMatrix.random(3, 3, p=0.5, seed=1)
print(R.dtype)                            # bool (1 bit per element)
```

## See also

* [[docs/functions/pycauset.matrix.md|pycauset.matrix]], [[docs/functions/pycauset.zeros.md|zeros]], [[docs/functions/pycauset.empty.md|empty]]: the usual ways to make one
* [[docs/classes/matrix/pycauset.MatrixBase.md|MatrixBase]]: attributes, indexing and operators
* [[docs/classes/matrix/index.md|Matrix classes]]: the structured classes, which store less
* [[guides/Matrix Guide.md|Matrix Guide]]
