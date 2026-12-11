# Differences from NumPy

NumPy is PyCauset's reference. The same names, shapes, operators, broadcasting, result dtypes
and linear-algebra conventions, and every operation is checked against NumPy cell by cell, for
every dtype, structure class and view. Where PyCauset differs, it differs on purpose, and this
page lists each case with the reason and the way back to NumPy's behaviour. The second half lists
what NumPy has that PyCauset does not have (yet). Every code block on the page runs as written.

The differences come from four choices:

| choice | what you notice |
|---|---|
| small dtypes stay small | Python integers are `int32`; `float32` with `float64` stays `float32` (with a warning); 8 and 16-bit integer division gives `float32` |
| integers never wrap | an integer result widens when its values need it, so its dtype can depend on the values ([[guides/Value Bounds|Value Bounds]]) |
| structure is stored, not computed | the empty part of a triangle or diagonal stays 0 against `inf` and `nan`; antisymmetric matrices read `-0.0` below a stored `0.0` |
| views are values | `A.T`, slices and `A += B` never share writes with another object |

The complete dtype rules are in [[internals/DType System|DType System]].

## Deliberate differences

### Result dtypes

* **Integer arithmetic never wraps.** A result dtype widens when the values need it, so it can
  depend on the values, not only on the operand types: `int8` 100 + 100 is `int16` 200 (NumPy:
  `int8` -56), while 1 + 1 stays `int8`. A non-negative result past `int64` is `uint64`; past 64
  bits PyCauset raises `OverflowError`. The same
  holds for products (`C @ C` of a causal matrix is `int8`, `int16` or `int32` by its size), for
  a Python integer outside the dtype (`int8 M + 300` is `int16`; NumPy raises `OverflowError`),
  for `uint8 - uint8` that can go negative (`int16`; NumPy wraps), and for `uint64` with a
  signed operand (exact, or `OverflowError`; NumPy gives `float64`). See
  [[guides/Value Bounds|Value Bounds]].
* **Booleans print as 1 and 0**, not `True` and `False` (`print(c.C)` of a causal matrix shows a
  0 / 1 matrix); the dtype is still bool, and `np.asarray` gives NumPy's bool array.
* **bool `+`, `-` and `@` count** (`True + True` is 2), in `int8` for `+` / `-`, without a
  warning (NumPy's `bool - bool` raises). `bool * bool` stays bool, as in NumPy.
* **Python integers default to `int32`** (`pc.matrix([ [1, 2] ])`, `pc.vector([1, 2])`, the dtype
  `int`, and `uint` is `uint32`), widened to `int64` or `uint64` when a value needs it; NumPy
  uses `int64` (`uint64`). Typed input keeps its dtype: a NumPy `int64` array stays `int64`.
  `pc.array` follows `pc.matrix` / `pc.vector`; a list given where an operand is expected
  (`pc.asarray([1, 2])`, `pc.add(A, [1, 2])`, `pc.matmul([ [1, 2] ], B)`, `pc.materialize`) is
  imported as NumPy imports it, so its Python integers are `int64`.
* **`float32` with `float64` stays `float32`**, and `complex64` with `float64`, or `complex128`
  with `float32`, is `complex64`, with a `PyCausetDTypeWarning`; NumPy widens (`complex128`). The same for a NumPy `float32` scalar:
  `float64 M * np.float32(2)` is `float32`. A NumPy `float64` / `complex128` scalar with a
  `float32` / `complex64` operand is likewise rounded to it first, then the arithmetic runs in
  single precision: `float32 M / np.float64(3.4028238e38)` divides by `inf` (0), where NumPy's
  float64 result is a finite float32 value. Comparisons are exact (the scalar is not rounded). Half precision (`float16`, `complex_float16`) with a
  wider float widens, as in NumPy.
* **Integer / integer of 8 or 16 bits is `float32`** (which holds both operands exactly); NumPy
  gives `float64`. With a 32 or 64-bit integer, or a Python `int`, it is `float64`,
  as in NumPy.

```python
import pycauset as pc
import numpy as np
import warnings

warnings.simplefilter("ignore", pc.PyCausetDTypeWarning)

a = np.array([ [100] ], dtype=np.int8)
assert (pc.matrix(a) + pc.matrix(a)).dtype == "int16"        # NumPy: int8 (-56)
assert pc.matrix([ [1, 2] ]).dtype == "int32"                    # NumPy: int64
x32 = pc.matrix(np.ones((2, 2), dtype=np.float32))
assert (x32 + pc.matrix(np.ones((2, 2)))).dtype == "float32"   # NumPy: float64
```

### Linear algebra

* **Single-precision input is solved in single precision** (`solve`, `inv`, `eigh`, `eig`,
  `svd`, ...): float16 / float32 in float32, complex64 in complex64. The result dtype is NumPy's
  (except `eig` / `eigvals`, below), but NumPy computes in double and rounds the result, so its float32 results are 20 to 1,000
  times closer to the exact ones (n = 300: `eigvalsh` 20-70x, `inv` and `solve` several
  hundred times). Convert first, `pc.solve(A.astype("float64"), b)`, for NumPy's digits.
* **`eig` and `eigvals` always return complex values and vectors** (complex64 for
  single-precision input, complex128 otherwise): `pc.eigvals(pc.matrix([ [2.0, 1.0], [0.0, 3.0] ]))`
  is complex128 `[2+0j, 3+0j]`, where NumPy returns float64 when every eigenvalue is real. Take
  `np.asarray(w).real` when you know they are; `eigh` / `eigvalsh` give real eigenvalues.
* **`norm` of single-precision input sums in double**: `norm([3e19, 4e19])` in float32 is 5e19
  (NumPy: `inf`).
* **Float sums add in another order than NumPy's** (`sum`, `mean`, `trace`), so they can differ
  in the last digits, as NumPy's own pairwise sum differs from the exact one. A scaled view sums
  its stored values and multiplies once: `pc.sum(0.1 * C)` of a causal matrix is 0.1 times its
  relation count, where the copy `(0.1 * C).copy()` adds one stored 0.1 per relation.
* **`pinv` treats singular values up to `max(m, n) * eps * max(s)` as zero**: NumPy's
  `pinv(a, rtol=None)`. NumPy's own default (`rcond=1e-15`) keeps more of them, which matters
  for single-precision input.
* **`lstsq` returns the solution `x` only**: NumPy's `lstsq(a, b)[0]`, without the residuals,
  rank and singular values NumPy returns with it.
* **`qr` of a complex matrix** can give a row of R (and the matching column of Q) of the
  opposite sign to NumPy's; `Q @ R` is the same.

### Values and views

* **The empty part of a triangular or diagonal matrix stays 0** when the matrix is scaled by
  `inf` or `nan` (NumPy: `0 * inf` is `nan`).
* **Products skip structural zeros**: in `A @ B` and `A @ v` a term with a structural zero (the
  empty part of a triangle, a diagonal matrix's off-diagonal, an antisymmetric diagonal) is 0
  even against `inf` or `nan`: `pc.diag(d) @ X` with `X[0, 1] = inf` is `inf`
  in row 0 only, where NumPy's product of the exported arrays has `nan` in every other row of
  column 1. A stored zero follows NumPy: a causal matrix's False entries times `inf` give `nan`.
  **Complex operands are the exception in this release**: a triangular, causal or antisymmetric
  matrix times a complex matrix (or a complex32 vector), and a complex triangular or
  antisymmetric matrix times a real matrix, give NumPy's `nan` where a structural zero meets an
  `inf` or `nan`. Real structured matrices times complex64 / complex128 vectors, and diagonal and
  identity matrices with any operand, keep the rule.
* **Single-precision products past the float32 range** can differ from NumPy in `inf` against
  `nan`: some routes add the terms in double precision, so a term past the range (4 x 3e38) and
  an infinite term give `-inf` where NumPy's float32 sum, which overflows the first term to `inf`
  first, gives `nan` (a float32 triangle times a matrix). Values inside the range are not affected.
  Division is not a product here: `T / 0.0` is NumPy's quotient everywhere (`inf`, and `nan`
  for 0 / 0, the empty part included) and a dense result.
* **No floating-point warnings**: division by zero, overflow and invalid operations give
  NumPy's values (`inf`, `nan`) without NumPy's `RuntimeWarning` ("divide by zero encountered"),
  and `np.errstate` / `np.seterr` do not apply. Check results with `np.isfinite` where it
  matters.
* **`astype` of `nan`, `inf` or an out-of-range float to an integer dtype** gives NumPy's values
  on x86 (C leaves them undefined; `nan` into int32 is -2^31), a complex value by its real part.
  Into uint64, `inf` and values from 2^64 give 0 on Linux and 2^63 on Windows, as NumPy's builds
  there do.
  One exception: NumPy's uint32 values depend on the array's length (`-3e9` is 1294967296 in
  an array of up to 3 elements, 2147483648 in a longer one, on x86 with AVX2); PyCauset always gives the first (int64, wrapped).
* **`inf` or `nan` into an integer element always raises**, as NumPy does for a Python float
  (`OverflowError` for `inf`, `ValueError` for `nan`), for a NumPy float scalar too: NumPy
  raises there for signed dtypes but stores a platform-dependent value for unsigned ones
  (`uint8 a[0] = np.float64(np.inf)` is 0). A 0-d array (`np.array(np.inf)`,
  `np.array(300.)`) is cast as NumPy casts it, into an element or a block of any class.
* **An out-of-range NumPy scalar raises for every key**: `int8 v[np.array([0, 2])] =
  np.int64(300)` (an index array, a list or a mask) raises `OverflowError`, as NumPy does for an element or a
  slice; NumPy's index-array and mask writes store the wrapped 44 there. A 0-d array
  (`np.array(300)`) is cast as NumPy casts it, for every key.
* **`datetime64` / `timedelta64` values are refused** (`TypeError`, as the constructors refuse
  those dtypes) in element and block writes; NumPy stores their integer counts
  (`np.datetime64("2020-01-01")` into int32 is 18262).
* **A Hermitian matrix's diagonal stays real** (a skew-Hermitian one's imaginary) under every
  real factor: `2 * H` with `H[0, 0] = inf` reads `inf + 0j` (NumPy's complex product gives
  `inf + nan j`), and `H * inf` keeps a 0 imaginary part on the diagonal. The part that is not
  stored is a structural zero, as the empty part of a triangle; the stored part follows NumPy,
  so `H * 0` reads `nan + 0j` there (`inf * 0`, as `M * 0` of any class).
* **An antisymmetric matrix's lower triangle is the negated upper one**, so it reads `-0.0` below
  a stored `0.0`: `A - A.T` and `pc.antisymmetric(a)` have `-0.0` where NumPy's `a - a.T` has
  `0.0` (skew-Hermitian matrices likewise). Values are equal; only `np.signbit` and `1 / x`
  tell. This keeps a scaled view and its stored copy bit for bit the same (`-0.5 * (C - C.T)`
  and `pc.materialize` of it), which `0.0` on both sides would not.
* **A structured copy has `+0.0` in its empty part**: a view under a negative factor reads
  NumPy's `-0.0` there (`(-D)[0, 1]`, `D * -2.5`), and its copy (`.copy()`, `pc.materialize`)
  `+0.0`, since the class stores no value there. Values are equal; only `np.signbit`, `1 / x`
  or `copysign` tell (`N / (-D)` has `-inf` where `N / (-D).copy()` has `inf`).
* **Chained factors fold into one**: `-(2 * v)` is `v` under the factor -2, so with `v = -0.5j`
  (stored `-0.0 - 0.5j`) it reads `(-2) * (-0.0) = +0.0` in its real part, `0.0 + 1j`; NumPy
  goes step by step, `2 * v` is `0.0 - 1j` (its complex product `-0.0 + 0.0`) and the negation
  `-0.0 + 1j`. Values are equal; only `np.signbit` and `1 / x` tell.
* **Results never share writes with their operands**: `pc.diagonal(A)` is a copy, and writing
  into `A` does not change an earlier `A.T` (NumPy's are views of the same memory).

```python
A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
At = A.T
A[0, 1] = 9.0
assert At[1, 0] == 2.0     # NumPy's A.T would show 9.0
```

### Objects

* **Matrices and vectors only**: no arrays beyond 2-D and no `reshape`. `pc.matrix` takes 2-D
  input, `pc.vector` 1-D, `pc.array` either. A vector is not a 1 x n matrix, and `v @ w.T` of two
  vectors is their outer product. An element-wise operation of two vectors where either is
  transposed has NumPy's shape `(1, n)` (`v + w.T`, `v.T + w`); two plain vectors give `(n,)`.
* **NumPy's ufuncs do not apply**: `np.sin(M)` and `np.abs(M)` raise `TypeError`. Convert with
  `np.asarray(M)` first.
* **A size or count may be a whole-number float**: `pc.causet(1e3)`, `pc.zeros(2.0)`,
  `pc.DenseMatrix(3.0)`, `k=10.0`, `pc.set_num_threads(4.0)` (NumPy raises `TypeError` for a
  float shape). `2.5`, `nan`, `inf` and `True` still raise `TypeError`.
* **`M.dtype` is PyCauset's dtype name**, a string such as `"float64"` or `"complex_float32"`, not
  a `numpy.dtype`: `np.dtype(M.dtype)` works for the real dtypes only, and `np.result_type(M)`
  raises. NumPy's dtype of the values is `np.asarray(M).dtype`. An export to a dtype PyCauset does
  not store (`np.asarray(M, dtype=object)`, `longdouble`, strings) is NumPy's `astype` of the
  export.
* **Operators take PyCauset objects, NumPy arrays and scalars, not lists**: `A + [1, 2]` raises
  `TypeError`, and so do the comparisons (`v == [1, 2, 3]`: NumPy compares element-wise, and
  Python's fallback would compare identities); `pc.add(A, [1, 2])` works.
* **A masked array is read as its data** (`np.ma`; its mask is dropped, as `np.asarray` drops
  it), and an `np.matrix` operand as an array: `M * np.matrix(X)` is element-wise (NumPy's
  `np.matrix` product is the matrix product). Fill a masked array first (`m.filled(0.0)`), and
  use `@` for products.
* **`pc.zeros`, `pc.ones` and `pc.empty` take `dtype` as a keyword only**:
  `pc.zeros(3, dtype="int32")`; `pc.zeros(3, "int32")` raises `TypeError` (NumPy takes it
  positionally).
* **`pc.save` creates missing directories**: `pc.save(M, "new/dir/m.pycauset")` makes
  `new/dir`; `np.save` raises `FileNotFoundError`.
* **Import PyCauset before NumPy**: the two libraries' BLAS thread pools otherwise slow each
  other down ([[guides/Performance Guide|Performance Guide]]).

## What PyCauset does not have (yet)

Checked on the current release; each raises (no silent substitute). The right column is the way
round it.

| NumPy | PyCauset | instead |
|---|---|---|
| `abs(M)`, `np.abs(M)` | `TypeError` | `pc.matrix(np.abs(np.asarray(M)))` |
| `M ** 2` | `TypeError` | `M * M` (element-wise), `pc.matrix_power(M, 2)` (the matrix power) |
| `M // k`, `M % k` | `TypeError` | through NumPy: `np.asarray(M) // k` |
| `M << k`, `M >> k`, `np.left_shift`, `np.right_shift` | `TypeError` | through NumPy: `np.asarray(M) << k` |
| `M.max(axis=0)`, `M.min(axis=1)`, `pc.max(M, axis=0)` | `TypeError` | `M.max()` (the whole matrix); `sum` and `mean` take `axis` |
| `M.std()`, `var`, `cumsum`, `prod`, `argmax`, `sort`, `clip`, `round` | `AttributeError` | NumPy on `np.asarray(M)` |
| `M.flatten()`, `ravel`, `reshape` | `AttributeError` | `np.asarray(M).ravel()` |
| `float(M)`, `M.item()` of a 1 x 1 matrix | `TypeError`, `AttributeError` | `M[0, 0]` |
| `np.eye(n)` | no `pc.eye` | `pc.identity(n)` (an `IdentityMatrix`; `dtype=` as usual) |
| `np.arange(n)` | no `pc.arange` | `pc.vector(np.arange(n))` |
| random matrices | no `pc.random` | `pc.matrix(np.random.default_rng(0).standard_normal((n, n)))` |
| `np.where`, `np.concatenate`, `np.hstack`, `np.kron`, `np.sqrt`, `np.exp`, ... | absent | NumPy, then `pc.matrix(...)` |
| `longdouble` (`float128`) operands or input (`M * np.longdouble(2)`, `pc.matrix(a128)`), where it is wider than float64 (Linux x86; on Windows `longdouble` is float64 and is accepted) | `TypeError` ("Unsupported NumPy dtype") | `astype(np.float64)` first; an export can still be cast to it (above) |

```python
M = pc.matrix([ [1.0, -2.0], [3.0, 4.0] ])
assert np.array_equal(np.abs(np.asarray(M)), [ [1.0, 2.0], [3.0, 4.0] ])
assert M.max() == 4.0 and np.array_equal(np.asarray(M.sum(axis=0)), [4.0, 2.0])
assert M[0, 0] == 1.0
I3 = pc.identity(3)
v = pc.vector(np.arange(5))
```

### A causal set from a matrix

`pc.causet(C)` (or `pc.causet(matrix=C)`, `pc.CausalSet(C)`) takes a square PyCauset matrix, NumPy
array or nested list of 0 and 1, 1 where element i precedes element j. It must be a partial
order: antisymmetric and transitive (the closure, not only the links), and **naturally
labelled**: relations above the diagonal only (relabelling comes in a later release). PyCauset
uses the **strict** relation (x < y, a zero diagonal; see [[guides/Causal Sets|Causal Sets]]):
set diagonal entries (the reflexive x <= x) are dropped with a `PyCausetWarning`. Values other
than 0 / 1 are refused (`pc.causal_matrix(M)` makes the causal matrix of
any matrix's non-zeros). Such a set was not sprinkled: it has no coordinates (`plot_embedding`
raises; `pc.plot` and `plot_hasse` draw it in layers), its `seed` is `None`, and its `spacetime`
and `density` are placeholders.

```python
C = pc.causal_matrix(np.triu(np.ones((4, 4), dtype=bool), 1))   # a 4-element chain
c = pc.causet(C)
assert len(c) == 4 and c.relation_fraction() == 1.0 and c.seed is None
import warnings
with warnings.catch_warnings(record=True):            # "the 3 diagonal entries ... are dropped"
    d = pc.causet([ [1, 1, 1], [0, 1, 1], [0, 0, 1] ])   # a chain of 3, written reflexively
assert len(d) == 3 and d.relation_fraction() == 1.0
```

### Block matrices

Block matrices are experimental in Release 1. A block matrix (`pc.matrix(((A, B), (B, A)))`,
[[guides/Matrix Guide|Matrix Guide]]) supports `+`, `-`, `*`, `/` (with a matrix or a scalar),
`-A`, `@` with another matrix, `.T`, `.conj()`, `.H`, comparisons, `A[i, j]`,
`A[r0:r1, c0:c1]`, `np.asarray`, `pc.matrix_power`, `pc.save` and `pc.load`. It does not have
element assignment, `A[i]` (a row), `len`, `copy`, `astype`, `sum`, `max` / `min`, or `@` with
a vector (use an n x 1 matrix); and `trace`, `det`, `slogdet`, `inv`, `solve`, `lstsq`, `svd`,
`svdvals`, `eigh`, `eigvalsh`, `eig`, `eigvals`, `eigvals_arnoldi`, `norm`, `qr`, `lu`,
`cholesky`, `pinv`, `cond`, `matrix_rank` and `materialize` raise `TypeError`. For those, assemble it: `pc.matrix(np.asarray(A))`.

## See also

- [[guides/Value Bounds|Value Bounds]]
- [[guides/Matrix Guide|Matrix Guide]]
- [[guides/Numpy Integration|NumPy Integration]]
- [[guides/Linear Algebra Operations|Linear Algebra Operations]]
- [[internals/DType System|DType System]]
- [[project/protocols/NumPy Alignment Protocol.md|NumPy Alignment Protocol]]
