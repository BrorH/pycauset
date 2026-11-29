# pycauset.diagonal

```python
pycauset.diagonal(a, offset=0, axis1=0, axis2=1)    # also A.diagonal(offset)
```

NumPy's `diagonal`: the elements `a[i, i + offset]` of a matrix as a new vector of `a`'s dtype.
`offset > 0` reads above the main diagonal, `offset < 0` below; past the corner the result is
empty, as in NumPy. Works for every structure, dtype and view (a causal matrix's diagonal is all
`False`; `(2 * A.T).diagonal(1)` applies the view), computed by the engine in O(length) for every
class but a window of a structured matrix, which is written out first.

Differences from NumPy: NumPy returns a read-only view of the array; this is a copy. `axis1` /
`axis2` select the transpose (`axis1=1, axis2=0`) as in NumPy; a vector raises `ValueError`
(NumPy's message). To build a diagonal matrix use [[docs/functions/pycauset.diag.md|pycauset.diag]].

## Examples

```python
import pycauset as pc

A = pc.matrix([[1, 2, 3], [4, 5, 6]])
assert list(pc.diagonal(A)) == [1, 5]
assert list(A.diagonal(1)) == [2, 6]
assert list(pc.diagonal(A, -1)) == [4]
```

## See also

* [[docs/functions/pycauset.diag.md|pycauset.diag]]
* [[docs/functions/pycauset.trace.md|pycauset.trace]]
