---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.expm

```python
pycauset.expm(a)
```

The matrix exponential e^A (SciPy's `scipy.linalg.expm`). `exp` is element-wise.

SciPy's algorithm: Pade approximation with scaling and squaring (Al-Mohy & Higham 2009), its
degree and the number of squarings chosen from norms of powers of A as SciPy chooses them.
Every dtype, structure and view, in NumPy's LAPACK dtype (as SciPy): integers and bool in
float64, float16 / float32 in float32, complex_float16 / complex_float32 in complex64,
complex128 as is.
Structure is kept: a diagonal matrix gives the diagonal of `exp` of its diagonal, an identity
`s I` gives `e^s I`; a real symmetric or a Hermitian matrix gives `V diag(e^w) V^H` by `eigh`,
of its own class; a triangular matrix gives a `TriangularMatrix` (a lower view a lower one),
and a strictly triangular one, such as a causal matrix, the finite series `I + C + C^2 / 2! +
...` up to the first power that is zero (exact arithmetic would end it at the longest chain).

## Parameters

* **a** (*matrix or array-like*): Square.

## Returns

* **matrix**: e^A, in the LAPACK dtype.

## Raises

* **numpy.linalg.LinAlgError**: Not square.
* **MemoryError**: The dense computation (about 9 n^2 values) does not fit the free RAM.

## Examples

```python
import pycauset as pc

A = pc.matrix([ [0.0, 1.0], [-1.0, 0.0] ])  # a rotation generator
print(pc.expm(A))
# [ [ 0.54030231  0.84147098]
#   [-0.84147098  0.54030231]]
C = pc.causal_matrix([ [0, 1, 1], [0, 0, 1], [0, 0, 0] ])
E = pc.expm(C)  # I + C + C^2 / 2: a unit upper triangle
print(type(E).__name__)  # TriangularMatrix
print(E)
# [ [1.  1.  1.5]
#   [0.  1.  1. ]
#   [0.  0.  1. ]]
```

## See also

* [[docs/functions/pycauset.logm.md|pycauset.logm]]: the matrix logarithm (its inverse)
* [[docs/functions/pycauset.sqrtm.md|pycauset.sqrtm]]: the principal square root
* [[docs/functions/pycauset.exp.md|pycauset.exp]]: the element-wise exponential, not the matrix one
* [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
