# pycauset.IdentityMatrix

```python
class pycauset.IdentityMatrix(rows, cols=None, dtype="float64")
```

The identity (ones on the diagonal), possibly rectangular. Stores no elements and is
read-only. Supported dtypes: every dtype.
[[docs/functions/pycauset.identity.md|pycauset.identity]] also accepts `[rows, cols]` or a
matrix/vector whose shape to copy.

A scalar multiple `k * I` (and `-I`) can be an identity with a factor, still with no stored
elements (`2 * I`). Scalar factors (`*`, `/`, `-I`) and `I.astype(dtype)` give an
`IdentityMatrix`, a [[docs/classes/matrix/pycauset.DiagonalMatrix.md|DiagonalMatrix]] or a
`DenseMatrix`, depending on the dtypes and the shape; the values and the result dtype are always
right (an integer identity times an integer stays integer, widening when the value needs it:
`300 * I` of an int8 identity is int16). The rule for which class comes out is being reworked in
a later release. `I + 1` is dense.

## Example

```python
import pycauset as pc

I = pc.IdentityMatrix(2, 3)
print(I)
# [ [1. 0. 0.]
#   [0. 1. 0.]]
J = 2 * pc.IdentityMatrix(3)      # still nothing stored: a factor
print(type(J).__name__, J.scalar) # IdentityMatrix (2+0j)
print(pc.trace(pc.IdentityMatrix(10**6)))   # 1000000.0, from the structure
```

## See also

* [[docs/functions/pycauset.identity.md|pycauset.identity]], [[docs/functions/pycauset.I.md|pycauset.I]]: the ways to make one
* [[docs/classes/matrix/pycauset.DiagonalMatrix.md|DiagonalMatrix]]: a general diagonal
* [[docs/classes/vector/pycauset.UnitVector.md|UnitVector]]: a column of the identity
* [[docs/classes/matrix/pycauset.MatrixBase.md|MatrixBase]]
