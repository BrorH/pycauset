---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.sqrtm

```python
pycauset.sqrtm(a)
```

The principal matrix square root X, X @ X = A (SciPy's `scipy.linalg.sqrtm`). `sqrt` is
element-wise.

SciPy's algorithm: a Schur form A = Z T Z^H (LAPACK `?gees`), the square root of T by the
recursive blocked method of Deadman, Higham & Ralha (real 2 x 2 blocks by Higham's formula),
then Z sqrt(T) Z^H. Every dtype, structure and view, in NumPy's LAPACK dtype (as SciPy). A real
matrix has a real result unless an eigenvalue is a negative real number; then the result is
complex (complex64 / complex128), the principal root.
Structure is kept: a diagonal or identity matrix maps its diagonal (as `sqrt`, complex for a
negative entry), a real symmetric or Hermitian matrix is `V diag(sqrt(w)) V^H` by `eigh` (its
class; with a negative eigenvalue a real symmetric one gives a complex `SymmetricMatrix`, a
Hermitian one a dense matrix), a triangular matrix gives a `TriangularMatrix`.
A singular matrix (an eigenvalue exactly 0) or a perturbed Sylvester solve warns with
`PyCausetLinAlgWarning`, as SciPy's `LinAlgWarning`: the root may then be inaccurate or not
exist (a nonzero nilpotent matrix, such as a causal matrix, has none: inf appears).

## Parameters

* **a** (*matrix or array-like*): Square, finite.

## Returns

* **matrix**: The principal square root.

## Raises

* **numpy.linalg.LinAlgError**: Not square, or the Schur decomposition did not converge.
* **ValueError**: `a` holds inf or nan (SciPy returns nan there).
* **MemoryError**: The dense computation does not fit the free RAM.

## Examples

```python
import pycauset as pc

A = pc.matrix([ [1.0, 3.0], [1.0, 4.0] ])
X = pc.sqrtm(A)
print(X)
# [ [0.75592895 1.13389342]
#   [0.37796447 1.88982237]]
print(pc.norm(X @ X - A) < 1e-12)  # True
print(pc.sqrtm(pc.diag([4.0, -1.0])))  # a negative eigenvalue: complex
# [ [2.+0.j 0.+0.j]
#   [0.+0.j 0.+1.j]]
```

## See also

* [[docs/functions/pycauset.expm.md|pycauset.expm]]: the matrix exponential
* [[docs/functions/pycauset.logm.md|pycauset.logm]]: the matrix logarithm
* [[docs/functions/pycauset.sqrt.md|pycauset.sqrt]]: the element-wise square root, not the matrix one
* [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
