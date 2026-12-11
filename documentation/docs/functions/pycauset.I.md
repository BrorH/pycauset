# pycauset.I

```python
pycauset.I(rows, cols=None, dtype="float64")
```

The [[docs/classes/matrix/pycauset.IdentityMatrix.md|IdentityMatrix]] class under a short
name: `I(n)` is the n x n identity, `I(rows, cols)` has ones on the diagonal up to
`min(rows, cols)` (the first argument is `rows` by keyword: `I(rows=3)`). Nothing is stored. For an identity shaped like a matrix or vector, use
[[docs/functions/pycauset.identity.md|pycauset.identity]].

## Usage

```python
import pycauset as pc

eye = pc.I(1000)          # 1000 x 1000, no storage
print(type(eye).__name__, eye[5, 5], eye[5, 6])   # IdentityMatrix 1.0 0.0
print(pc.I(2, 3))         # ones at (0, 0) and (1, 1)
# [ [1. 0. 0.]
#   [0. 1. 0.]]
A = pc.matrix([ [4.0, 1.0], [2.0, 3.0] ])
print(A - 2 * pc.I(2))    # a shift, without building the identity
# [ [2. 1.]
#   [2. 1.]]
like = pc.identity(pc.zeros((2, 4)))   # 2 x 4, from a matrix's shape
```

## See also

* [[docs/classes/matrix/pycauset.IdentityMatrix.md|IdentityMatrix]]: the class itself
* [[docs/functions/pycauset.identity.md|pycauset.identity]]: an identity shaped like a matrix or vector
* [[docs/functions/pycauset.diag.md|pycauset.diag]]: a general diagonal matrix
