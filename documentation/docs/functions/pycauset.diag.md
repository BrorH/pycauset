# pycauset.diag

```python
pycauset.diag(v, k=0)
```

NumPy's `diag`. A 1-D input (a PyCauset vector or a list / NumPy array) gives a
[[docs/classes/matrix/pycauset.DiagonalMatrix.md|pycauset.DiagonalMatrix]] with `v` on the
diagonal, in its dtype (every dtype; Python ints are int32, as in `pycauset.matrix`). The values
are written straight onto the diagonal: no n x n array is built. A 2-D input gives its `k`-th
diagonal as a vector, as [[docs/functions/pycauset.diagonal.md|pycauset.diagonal]] does.

Difference from NumPy: for a 1-D input only `k = 0` is supported (`TypeError` otherwise; a
`DiagonalMatrix` holds the main diagonal).

## Examples

```python
import pycauset as pc

D = pc.diag([1, 2, 3])            # DiagonalMatrix, int32
d = pc.diag(D)                    # its diagonal, a vector: [1, 2, 3]
D2 = pc.diag(pc.diagonal(pc.matrix([[1.0, 2.0], [3.0, 4.0]])))   # the diagonal part of a matrix
```

## See also

* [[docs/functions/pycauset.diagonal.md|pycauset.diagonal]]
* [[docs/functions/pycauset.identity.md|pycauset.identity]]
