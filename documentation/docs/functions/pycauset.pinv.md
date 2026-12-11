---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.pinv

```python
pycauset.pinv(a)
```

The Moore-Penrose pseudoinverse (NumPy's `linalg.pinv(a, rtol=None)`).

`A = U S V^H` gives `A+ = V S+ U^H`, singular values at or below `max(m, n) * eps * max(s)`
counting as zero (eps of the dtype computed in). That is NumPy's cutoff with `rtol=None`, not
its default: NumPy 2.4's default is `rcond=1e-15` whatever the dtype, which keeps round-off
singular values of single-precision input (a rank-2 float32 6 x 6 matrix: entries up to 6e8
in NumPy's default pseudoinverse, up to 0.4 here and with `rtol=None`).
Every dtype, structure and view, in NumPy's LAPACK dtype: integers and bool in float64,
float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
in complex64, complex128 as
is. Through `svd` and the engine's matmul; a `DiagonalMatrix` or `IdentityMatrix` from its
diagonal (1 / d above the cutoff, else 0), in O(n).

## Parameters

* **a** (*matrix or array-like*): m x n.

## Returns

* **DenseMatrix or DiagonalMatrix**: n x m, in the LAPACK dtype; a `DiagonalMatrix` for a diagonal or identity `a`.

## Raises

* **numpy.linalg.LinAlgError**: An infinite or nan element ("SVD did not converge").

## Examples

```python
import pycauset as pc

A = pc.matrix([ [1.0, 0.0], [0.0, 0.0] ])   # singular: inv would raise
print(pc.pinv(A))
# [ [1. 0.]
#   [0. 0.]]
```

## See also

* [[docs/functions/pycauset.inv.md|pycauset.inv]]: the matrix inverse
* [[docs/functions/pycauset.lstsq.md|pycauset.lstsq]]: the least-squares solution
* [[docs/functions/pycauset.svd.md|pycauset.svd]]: the singular value decomposition
* [[docs/functions/pycauset.matrix_rank.md|pycauset.matrix_rank]]: the numerical rank
