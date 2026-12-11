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
assert I[1, 1] == 1.0 and I[1, 2] == 0.0
```
