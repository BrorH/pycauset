# pycauset.MatrixBase

Base class of every matrix. Not constructed directly; its methods are available on all
[[docs/classes/matrix/index.md|matrix classes]].

## Attributes

* **dtype** (*str*): element type, e.g. `"float64"`, `"int32"`, `"bool"`,
  `"complex_float32"`. It also compares equal to NumPy's dtypes and to every dtype token the
  constructors accept: `A.dtype == np.float64`, `C.dtype == "complex64"`, `== pc.float64`.
* **shape** (*tuple*): `(rows, cols)`; **size** (*int*): `rows * cols` (attributes, as in NumPy). Also `rows()`, `cols()`.
* **T**, **H**: transpose and conjugate transpose. O(1): they share storage.
* **backing_file** (*str*): `":memory:"` or the path of the file holding the data.
* **value_bounds** (*tuple or None*): `(lo, hi)`, the exact smallest and largest element (the
  implicit zeros of a structured class included; `(False, True)` for a causal matrix with a
  relation). Kept with the matrix until it changes and saved with it; computed once by a scan
  otherwise. `None` for complex dtypes, when an element is nan, and for an empty matrix.

## Element access

* `A[i, j]`, `A.get(i, j)`: a Python `bool`, `int`, `float` or `complex`. Integers are exact.
* `A[i, j] = v`, `A.set(i, j, v)`: NumPy assignment rules. An integer that doesn't fit the
  dtype raises `OverflowError`; a float assigned to an integer dtype is truncated; writing
  outside the stored part of a structure (e.g. below the diagonal of a
  `TriangularMatrix`) raises `ValueError`.
* NumPy's indexing for every structure: `A[0]` (a row), slices, index arrays and boolean
  masks (`A[A > 5]`), for reading and assignment: `A[0:2, 1:3] = 0`,
  `A[[0, 1], [2, 3]] = [5, 6]`. Dense slices with step 1 are views, everything else a copy; a
  principal window of a structured matrix (`T[2:5, 2:5]`) keeps its structure
  ([[guides/Matrix Guide|Matrix Guide]]).
* `A.fill(v)`: set every stored element (dense matrices).
* NumPy's `A.max()` and `A.min()` ([[docs/functions/pycauset.max.md|pycauset.max]]), `A.diagonal(offset=0)`,
  `A.sum(axis=None)`, `A.mean(axis=None)`, `A.any(axis=None)`, `A.all(axis=None)`,
  `A.astype(dtype)` (the class kept; to bool is `A != 0`), `A.copy()` (an independent copy, the
  class kept), `A.dot(B)` and `A.tolist()`, each the module function or one engine call. NumPy's
  functions use them (`np.sum(A, axis=1)`, `np.mean(A)`); their `dtype`, `out`, `keepdims`,
  `initial` and `where` keywords are not supported (TypeError when given).

## Linear algebra

`A @ B` and `A.trace()`, as on a NumPy array. The rest are functions, as in NumPy:
`pycauset.matmul`, `pycauset.eig`, `pycauset.eigh`, `pycauset.det`, `pycauset.slogdet`, ...

## Example

```python
import pycauset as pc

A = pc.zeros((2, 2), dtype="int16")
A[0, 1] = 300
assert A.dtype == "int16" and A[0, 1] == 300
assert (A.T)[1, 0] == 300
```
