# pycauset.IdentityMatrix

```python
class pycauset.IdentityMatrix(rows, cols=None, dtype="float64")
```

The identity (ones on the diagonal), possibly rectangular. Stores no elements and is
read-only. Supported dtypes: every dtype.
[[docs/functions/pycauset.identity.md|pycauset.identity]] also accepts `[rows, cols]` or a
matrix/vector whose shape to copy.

A scalar multiple `k * I` (and `-I`) is an identity with a factor, for every dtype: still no
stored elements (an integer identity times an integer stays integer, as NumPy). An operation
that changes the dtype but keeps zeros (`I * 0.5` or `I / 2` of an integer identity, float64)
gives a [[docs/classes/matrix/pycauset.DiagonalMatrix.md|DiagonalMatrix]] of `n` values; `I + 1`
is dense.

## Example

```python
import pycauset as pc

I = pc.IdentityMatrix(2, 3)
assert I[1, 1] == 1.0 and I[1, 2] == 0.0
```
