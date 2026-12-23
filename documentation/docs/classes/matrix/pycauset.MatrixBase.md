# pycauset.MatrixBase

Base class of every matrix. Not constructed directly; its methods are available on all
[[docs/classes/matrix/index.md|matrix classes]].

## Attributes

* **dtype** (*str*): element type, e.g. `"float64"`, `"int32"`, `"bool"`,
  `"complex_float32"`. It also compares equal to NumPy's dtypes and to every dtype token the
  constructors accept: `A.dtype == np.float64`, `C.dtype == "complex64"`, `== pc.float64`.
* **shape** (*tuple*): `(rows, cols)`; **size** (*int*): `rows * cols` (attributes, as in NumPy). Also `rows()`, `cols()`.
* **T**, **H**: transpose and conjugate transpose (also `A.transpose()`). O(1) views: they share
  storage (copy-on-write: writing into either one does not change the other; see the
  [[guides/Matrix Guide|Matrix Guide]]).
* **backing_file** (*str*): `":memory:"` or the path of the file holding the data.
* **writeable** (*bool*): `False` for a read-only matrix (the causal matrix of a set made from a
  sprinkle or a random generator): writing into it raises `ValueError`. Its views and copies are
  writable (`c.C.copy()`), as NumPy's `flags.writeable`.
* **real**, **imag**: the real and imaginary parts ([[docs/functions/pycauset.real.md|pycauset.real]],
  [[docs/functions/pycauset.imag.md|pycauset.imag]]); `np.real(A)` and `np.imag(A)` read them.
* **value_bounds** (*tuple or None*): `(lo, hi)`, the exact smallest and largest element (the
  implicit zeros of a structured class included; `(False, True)` for a causal matrix with a
  relation). Kept with the matrix until it changes and saved with it; computed once by a scan
  otherwise. `None` for complex dtypes, when an element is nan, and for an empty matrix.

## Element access

* `A[i, j]`: a Python `bool`, `int`, `float` or `complex`. Integers are exact.
* `A[i, j] = v`: NumPy assignment rules. An integer that doesn't fit the
  dtype raises `OverflowError`; a float assigned to an integer dtype is truncated; writing a
  non-zero value outside the stored part of a structure (e.g. below the diagonal of a
  `TriangularMatrix`) raises `ValueError`.
* NumPy's indexing for every structure: `A[0]` (a row), slices, index arrays and boolean
  masks (`A[A > 5]`), for reading and assignment: `A[0:2, 1:3] = 0`,
  `A[ [0, 1], [2, 3] ] = [5, 6]`. Slices of a dense matrix (any step, negative included) are views
  (copy-on-write: writing into either one does not change the other; see the
  [[guides/Matrix Guide|Matrix Guide]]); index arrays and masks give a copy; a principal window of a structured matrix (`T[2:5, 2:5]`) keeps its structure.
* `A.fill(v)`: set every element (`DenseMatrix` only; the other classes raise `TypeError`).
* NumPy's reductions, each with `axis` (None, 0 or 1) and `keepdims` (with an axis): `A.max()`
  and `A.min()` ([[docs/functions/pycauset.max.md|pycauset.max]]), `A.sum()`, `A.prod()`,
  `A.mean()`, `A.std(ddof=0)`, `A.var(ddof=0)`, `A.argmax()`, `A.argmin()`, `A.ptp()`, `A.any()`,
  `A.all()`; the running sum and product `A.cumsum(axis)`, `A.cumprod(axis)`
  ([[docs/functions/pycauset.cumsum.md|pycauset.cumsum]]); and `A.diagonal(offset=0)`,
  `A.astype(dtype)` (the class kept where the target dtype has it: an antisymmetric matrix to an
  unsigned dtype is a `DenseMatrix` of NumPy's values (no unsigned antisymmetric class); an
  `IdentityMatrix` gives an `IdentityMatrix`, `DiagonalMatrix` or `DenseMatrix` depending on the
  dtypes and shape; to bool is `A != 0`), `A.copy()` (an independent copy, the class kept), `A.dot(B)`, `A.tolist()`, `A.round(decimals=0)`
  ([[docs/functions/pycauset.round.md|pycauset.round]]; `round(A)` too), `A.clip(min, max)`
  ([[docs/functions/pycauset.clip.md|pycauset.clip]]), `A.reshape(shape)`
  ([[docs/functions/pycauset.reshape.md|pycauset.reshape]]), `A.ravel()`, `A.flatten()` (always a copy), `A.item(*index)` and
  `float(A)` / `int(A)` / `complex(A)` of a one-element matrix and `A.nonzero()` ([[docs/functions/pycauset.nonzero.md|nonzero]]), each the module function or one engine call. NumPy's
  functions use them (`np.sum(A, axis=1)`, `np.std(A)`, `np.argmax(A)`); their `dtype`, `out`,
  `initial` and `where` keywords are not supported (TypeError when given). NumPy functions
  without a PyCauset method (`np.trace`, `np.nansum` and the other `nan` functions,
  `np.count_nonzero`, `np.median`) export a copy: call `pc.trace(A)`, `pc.nansum(A)`,
  `pc.count_nonzero(A)`.

## Storage and views

* `A.is_lazy`: whether the elements are computed on read (a factor, transpose or conjugation
  view, a closure such as `C - C.T`, or a lazy product not computed yet;
  [[guides/Lazy Evaluation|Lazy Evaluation]]).
* `A.is_transposed()`, `A.is_conjugated()`: the view's flags; `A.scalar`: the view's factor
  (a complex number; `(2 * A).scalar == 2`).
* `A.conj()` (also `A.conjugate()`): the conjugate, an O(1) view.
* `A.backing_file`: `":memory:"` or the file's path;
  `A.is_temporary`: the storage goes with the object (RAM, or an automatically named file).
* `A.seed`: the seed a random matrix was drawn with (`causal_matrix(n, seed=7).seed == 7`; 0
  otherwise).
* `A.close()`: drop this object's hold on the storage now (other views keep it). Its
  elements are not read afterwards (`ValueError`); an identity matrix, which
  stores nothing, still takes part in operations.
* `A.save(path)`: [[docs/functions/pycauset.save.md|pycauset.save]].
* `A.ndim`: 2 (NumPy's attribute).

## Operators

* `+`, `-`, `*`, `/` element-wise with a matrix, a NumPy array or a scalar, on either side, with
  NumPy's broadcasting; unary `-` and `+`. Values and result dtypes are NumPy's except for the
  deliberate differences in [[guides/Differences from NumPy|Differences from NumPy]] (integers
  never wrap, for one). The class pages say which results keep a structure.
* `&`, `|`, `^`, `~`: element-wise logic for `bool`, bitwise for integer dtypes, on every class
  (NumPy's rules: see [[docs/functions/pycauset.bitwise_and.md|bitwise_and]]); a float operand
  raises `TypeError`.
* `==`, `!=`, `<`, `<=`, `>`, `>=`: element-wise, a `bool` matrix. `bool(A)` of more than one
  element raises `ValueError`, as in NumPy.
* `len(A)` is the number of rows, iteration gives the rows (vectors), and `x in A` tests the
  elements. Matrices can be pickled and copied (`copy.deepcopy`); they are not hashable.
* `abs(A)`, `A ** k`, `//`, `%`, the shifts and NumPy's math ufuncs (`np.abs(A)`, `np.sin(A)`,
  `np.add(A, 1)`) work element-wise and return PyCauset matrices
  ([[guides/Element-wise Math|Element-wise Math]]).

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

## See also

* [[docs/classes/matrix/index.md|Matrix classes]]: the subclasses and their dtypes
* [[docs/classes/vector/pycauset.VectorBase.md|VectorBase]]: the same for vectors
* [[docs/index.md|API Reference]]: every function, by topic
* [[guides/Matrix Guide.md|Matrix Guide]], [[guides/Lazy Evaluation.md|Lazy Evaluation]], [[guides/Differences from NumPy.md|Differences from NumPy]]
