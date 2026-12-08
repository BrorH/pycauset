# pycauset.IdentityMatrix

```python
class pycauset.IdentityMatrix(rows, cols=None, dtype="float64")
```

The identity (ones on the diagonal), possibly rectangular. Stores no elements and is
read-only. Supported dtypes: every dtype.
[[docs/functions/pycauset.identity.md|pycauset.identity]] also accepts `[rows, cols]` or a
matrix/vector whose shape to copy.

A scalar multiple `k * I` (and `-I`) that keeps the dtype is an identity with a factor: still no
stored elements (an integer identity times an integer stays integer, as NumPy, widening when
the value needs it: `300 * I` of an int8 identity is an int16 identity). An operation that
changes the dtype but keeps zeros (`I * 0.5` or `I / 2` of an integer identity, float64;
`I.astype(dtype)`; a small factor on a `bool` identity, `2 * I` being int8; a factor that
widens an unsigned identity, or `-I` of one; an integer factor past 2^53 in magnitude, which
the identity's float64 factor does not hold exactly for every value, up to `2**64 - 1` (`I * 2**62` and `I * 2**63` of
an int8 identity are int64 and uint64 diagonals)) gives a
[[docs/classes/matrix/pycauset.DiagonalMatrix.md|DiagonalMatrix]] of `n` values for a square
identity and a `DenseMatrix` for a rectangular one (a `DiagonalMatrix` is square); `I + 1` is
dense, and so are complex results of the half-precision dtypes.

## Example

```python
import pycauset as pc

I = pc.IdentityMatrix(2, 3)
assert I[1, 1] == 1.0 and I[1, 2] == 0.0
```
