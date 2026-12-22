# pycauset.VectorBase

Base class for all vector types.

Vectors are persistent objects (RAM-backed for small sizes; disk-backed for large sizes) and integrate with matrix operations.

## Shape and transposes

- `v.dtype`: the element type, as for matrices (see MatrixBase); `v.shape`: `(n,)`.
- A non-transposed vector behaves like a 1D array with shape `(n,)`.
- `v.T` (also `v.transpose()`) returns a transposed view, a row: shape `(1, n)`, indexed as NumPy
  indexes a `(1, n)` array (`v.T[0, 2]` is an element, `v.T[0]` the whole row, `v.T[:, 1:3]` a
  `(1, 2)` row). A view shares the storage (copy-on-write: writing into either one does not
  change the other; see the [[guides/Matrix Guide|Matrix Guide]]).
- `v.H` returns the conjugate-transpose view (for a real vector, the transpose).

## NumPy methods

`v.max()`, `v.min()`, `v.value_bounds`, `v.sum()`, `v.prod()`, `v.mean()`, `v.std()`, `v.var()`,
`v.argmax()`, `v.argmin()`, `v.ptp()`, `v.any()`, `v.all()`, `v.cumsum()`, `v.cumprod()`, `v.astype(dtype)`, `v.copy()`,
`v.tolist()`, `v.round(decimals)`, `v.clip(min, max)`, `v.real`, `v.imag`, `v.nonzero()`, `v.reshape(shape)`,
`v.ravel()` (the vector itself), `v.flatten()`, `v.item(*index)` and `float(v)` / `int(v)` /
`complex(v)` of a one-element vector, as the matrices' (see MatrixBase); NumPy's `np.sum(v)` /
`np.std(v)` use them.

## Elements and size

* `v.size` (also `len(v)`): the length; `v[i]` reads an element, `v[i] = x`
  writes one (NumPy's assignment rules; slices, index arrays and masks too).

## Storage and views

* `v.is_transposed()`, `v.is_conjugated()`: the view's flags; `v.scalar`: the view's factor (a
  complex number; `(2 * v).scalar == 2` for a float vector).
* `v.conj()` (also `v.conjugate()`): the conjugate, an O(1) view.
* `v.backing_file`: `":memory:"` or the file's path;
  `v.is_temporary`: the storage goes with the object (RAM, or an automatically named file).
* `v.seed`: 0 (the storage's random seed; matrices drawn at random record theirs).
* `v.close()`: drop this object's hold on the storage now (other views keep it). Its
  elements are not read afterwards (`ValueError`); an identity matrix or a unit vector, which
  stores nothing, still takes part in operations.
* `v.save(path)`: [[docs/functions/pycauset.save.md|pycauset.save]].
* `v.ndim`: 1 (NumPy's attribute).

## Fill

### `fill(value)`

Fill the vector with a scalar value.

This is an explicit full write. On very large disk-backed vectors, this can be a long I/O operation.

## Common operations

### Dot product

```python
v.dot(other) -> int | float | complex
```

Computes the dot product: an exact `int` for integer/bool vectors (`OverflowError` when the result
does not fit the type the value bounds give, as [[docs/functions/pycauset.dot.md|dot]]), a `float` for real float vectors, a `complex` if either is complex.
`v.dot(M)` with a matrix is `v @ M` (NumPy's `ndarray.dot`).

Notes:

- No implicit conjugation is applied. For a Hermitian-style inner product, use `v.conj().dot(other)` or `v.H @ other`.

### Matrix multiplication operator (`@`)

Vector `@` uses NumPy-like semantics:

- `v @ w` (vector @ vector) returns a scalar dot product.
- `v @ w.T` (column @ row) returns an outer-product matrix.
- `M @ v` is the matrix-vector product; `M @ v.T` multiplies by the row `(1, n)`: a `(k, 1)`
  matrix gives the `(k, n)` matrix, any other inner size raises `ValueError` (NumPy's matmul).

### Arithmetic

`+`, `-`, `*`, `/` with another vector (same length), a 1-D NumPy array or a scalar, on
either side, and unary `-` and `+` (a `TypeError` for bool, as NumPy). Element-wise, with the
same result dtypes as the equivalent 1 x n matrix operation (NumPy's, except for the deliberate
differences in [[guides/Differences from NumPy|Differences from NumPy]]; see the
[[guides/Vector Guide|Vector Guide]]).

## NumPy interoperability

### `__array__()`

Converts the vector to a NumPy array.

Note: this materializes the full vector in memory.

## See also

- [[docs/functions/pycauset.dot.md|pycauset.dot]]
- [[docs/functions/pycauset.sum.md|pycauset.sum]]
- [[docs/functions/pycauset.vector.md|pycauset.vector]]
- [[guides/Vector Guide|Vector Guide]]

