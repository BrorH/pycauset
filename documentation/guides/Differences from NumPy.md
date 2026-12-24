# Differences from NumPy

PyCauset follows NumPy: the same names, operators, broadcasting and linear-algebra
conventions, with results that agree value for value. This page is for a NumPy user who wants
to know where it does not. It starts with what is missing, then the differences that are
deliberate, and ends with edge cases that matter only to the last digit.

## What PyCauset does not have

PyCauset has matrices and vectors, nothing of three or more dimensions. A vector is not a 1 x n
matrix. `reshape`, `ravel` of a matrix and `flip` copy (NumPy returns a view where it can);
`concatenate`, `hstack`, `vstack` and `block` of matrices return a `BlockMatrix`, a grid of the
operands with no copy (`.copy()` assembles it); `float(M)`, `int(M)` and `complex(M)` of a
one-element matrix or vector work, as in NumPy 1.x (NumPy 2.5 raises `TypeError`). NumPy's element-wise math functions (`np.sin(M)`, `np.abs(M)`,
`abs(M)`), the tests (`np.isnan(M)`, `np.signbit(M)`), powers, `//`, `%` and shifts work ([[guides/Element-wise Math.md|Element-wise Math]]); its other ufuncs do not
accept PyCauset objects. Each of the following raises an error rather than doing something else, and
the right column is the way round it:

| NumPy | PyCauset | instead |
|---|---|---|
| `sort` | `AttributeError` | NumPy on `np.asarray(M)` |
| `np.ptp(M)` (NumPy 2 reduces with `np.maximum`) | `TypeError` | [`pc.ptp(M)`](../docs/functions/pycauset.ptp.md) or `M.ptp()` |
| a reduction of the whole matrix with `keepdims=True` | `TypeError` | the scalar; `keepdims` works with an `axis` |
| `out=`, `dtype=`, `where=`, `initial=` of a reduction | `TypeError` | the result, then `astype` |
| `np.random` (random matrices) | no `random` module | [`pc.matrix(np.random.random((3, 3)))`](../docs/functions/pycauset.matrix.md) |
| `M.reshape(2, 3, 4)`, `order="F"` | `ValueError` | NumPy on `np.asarray(M)` |
| `pc.triu(v)` of a 1-D vector (NumPy's `np.triu(v)` builds a square from it; on a PyCauset vector `np.triu` does that on an exported copy) | `ValueError` | `pc.triu(v.reshape(1, -1))` for its 1 x n row |
| `np.where(c, x, y)` on PyCauset objects | NumPy's own, on the exported values | [`pc.where(c, x, y)`](../docs/functions/pycauset.where.md) |
| `np.tensordot` with a result of 3 or more dimensions, `np.einsum`, ... | `ValueError`, `TypeError` or absent | NumPy on `np.asarray(M)`, then [`pc.matrix(...)`](../docs/functions/pycauset.matrix.md) |
| `np.sin(M, dtype=...)`, `where=`, `casting=` of an element-wise ufunc | `TypeError` | `np.sin(M).astype(...)`, [`pc.where`](../docs/functions/pycauset.where.md) |

The `pc` namespace has no `*_like` constructors, `transpose`, `squeeze`, `stack`, `tile`,
`repeat`, `roll`, `sort`/`argsort`/`unique`, `allclose`/`isclose`/`array_equal`,
`median`/`percentile`/`average`, `any`/`all` (use `M.any()`, `M.all()`), `einsum`, `fft` or
`random`. NumPy's own functions of these names take a PyCauset matrix by exporting a copy
([[guides/Numpy Integration|NumPy Integration]]).

```pycon
>>> import pycauset as pc
>>> import numpy as np
>>> M = pc.matrix([ [1.0, -2.0], [3.0, 4.0] ])
>>> abs(M)
DenseMatrix([[1., 2.],
             [3., 4.]], dtype=float64)
>>> M.max()
4.0
>>> M.sum(axis=0)
DenseVector([4., 2.], dtype=float64)
>>> pc.arange(3)
DenseVector([0, 1, 2], dtype=int64)
```

`longdouble` (`float128`) input raises `TypeError`; cast it with `astype(np.float64)` first.

## Differences on purpose

### Integers do not wrap

NumPy wraps around when an integer result does not fit; PyCauset widens the result:

```pycon
>>> pc.vector([100, 1], dtype="int8") * 2
DenseVector([200,   2], dtype=int16)
```

NumPy gives -56 for the first element. Reductions do the same: `sum` and `prod` of integers
are exact (an `int` for the whole matrix; along an axis `int64`, or `uint64` for non-negative
results past `int64`), and a product past 64 bits raises `OverflowError` where NumPy's wraps;
`ptp` along an axis raises where the range does not fit the dtype. The dtype of a result can therefore depend on the
values, not only on the operand types; past 64 bits PyCauset raises `OverflowError`.
The running sums and products (`cumsum`, `cumprod` and their nan forms) keep NumPy's dtype
(`int64`, `uint64` for unsigned input): they write each prefix as it is made, so a running value
past it raises `OverflowError` where NumPy's wraps. Their `dtype=` takes a dtype the operand casts
to safely only.
[[guides/Value Bounds|Value Bounds]] has the rules.

### Small dtypes stay small

A list of Python integers makes an `int32` vector when its values fit in it (else `int64`, or
`uint64` for values from 2^63), where NumPy makes `int64`. A NumPy array
keeps its own dtype:

```pycon
>>> pc.vector([1, 2])
DenseVector([1, 2], dtype=int32)
>>> pc.vector(np.array([1, 2]))
DenseVector([1, 2], dtype=int64)
```

Where NumPy would widen to `float64`, PyCauset stays in the smaller type, which keeps a large
single-precision matrix from doubling in size, and issues a `PyCausetDTypeWarning`
([`PyCausetWarning`](../docs/classes/core/pycauset.PyCausetWarning.md)) saying so. This
happens when a single-precision operand meets a double-precision one: `float32` with `float64`
gives `float32`, and `float32` or `complex64` with `complex128`, or `complex64`
with `float64`, gives `complex64` (NumPy: `complex128`). It also happens for the division
of two integers of 8 or 16 bits, which gives `float32` (it holds both exactly). A NumPy `float32`
scalar counts too: `A * np.float32(0.5)` of a float64 `A` is float32; use a Python float or
`np.float64`. Cast one operand with `.astype("float64")` to get NumPy's result.

### Booleans count

`+` and `-` of booleans count, in `int8`, where NumPy's `bool + bool` is a logical or and its
`bool - bool` raises. A Python int with a bool matrix counts in `int8` too (`B + 1`, `B * 3`,
`B << 1`, where NumPy gives `int64`), widened where the value needs it; the bitwise operators
`& | ^` give NumPy's `int64`. The matrix product of boolean matrices counts paths:

```pycon
>>> pc.vector([True, True]) + pc.vector([True, False])
DenseVector([2, 1], dtype=int8)
>>> B = pc.matrix([ [True, True], [False, True] ])
>>> B.dot(B)
DenseMatrix([[1, 2],
             [0, 1]], dtype=int32)
```

### Operands are numbers

A list, a tuple or an array operand is read as `np.asarray` reads it, and its elements must be
numbers or booleans. A list NumPy makes an `object` or string array of (`M + [2**70]`,
`M == ["a", "b"]`) raises `TypeError`, where NumPy computes with Python objects. An operand of
more than two dimensions raises `ValueError`. A vector's `@` and `dot` take PyCauset objects
and NumPy arrays only, not lists.

### Results do not share writes with their operands

In NumPy `A.T`, a slice and a diagonal share memory with `A`, so a later write into `A` shows
through them. In PyCauset they share memory as well, but the first write to either side gives
it its own copy: writing into `A` afterwards changes nothing that was made from it, and the
other way round. So `M[0]` is a new vector, and `M[0][0] = x` changes that vector, not `M`, and
raises nothing: write `M[0, 0] = x` (one key) to change `M`.

```pycon
>>> A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
>>> At = A.T
>>> d = pc.diagonal(A)
>>> A[0, 0] = 9.0
>>> At
DenseMatrix([[1., 3.],
             [2., 4.]], dtype=float64)
>>> d
DenseVector([1., 4.], dtype=float64)
```

### `A += x` and `out=` take no casting

`A += x` (and `-= *= /= //= %= **= &= |= ^= <<= >>=`) writes the result into `A`, as NumPy
does: the same object, and where the element-wise operation writes its result
itself, the same storage (no new matrix, no new file past the memory). `out=` does the same on
the element-wise functions and NumPy's ufuncs ([`pc.exp(A, out=B)`](../docs/functions/pycauset.exp.md), `np.add(A, B, out=C)`,
[`pc.maximum(A, B, out=C)`](../docs/functions/pycauset.maximum.md)). `A += x` is
[`pc.add(A, x, out=A)`](../docs/functions/pycauset.add.md).

The output must have the result's class, dtype and shape exactly; NumPy casts within a kind
(`float32 += float64`), PyCauset does not, and raises `TypeError` with `A` unchanged. So an
integer matrix plus a float, a triangle plus a dense matrix, and an integer sum that PyCauset
widens rather than wrap (`int8` 100 + 100) raise. A dense output is the exception: it holds any
class's values, so `A += A.T` (a symmetric result) works on a dense `A`.

```pycon
>>> A = pc.matrix([ [1, 2], [3, 4] ])
>>> A += 1
>>> A
DenseMatrix([[2, 3],
             [4, 5]], dtype=int32)
>>> A += 0.5
Traceback (most recent call last):
  ...
TypeError: add: the result is a DenseMatrix of dtype float64 and shape (2, 2); the output is a DenseMatrix of dtype int32 and shape (2, 2) (no casting)
```

As with any write, a copy that shares `A`'s storage keeps its values (copy on write): `B = A.copy();
A += 1` leaves `B` as it was. `A @= B` is `A = A @ B`, a new matrix (NumPy writes the product
into `A`).

### No floating-point warnings

Division by zero, overflow and invalid operations give NumPy's values (`inf`, `nan`) without
NumPy's `RuntimeWarning`; `np.errstate` and `np.seterr` have no effect on PyCauset. Check a
result with `pc.isfinite` (or `np.isfinite`, which calls it):

```pycon
>>> M = A / 0.0
>>> bool(pc.isfinite(M).all())
False
```

### Structure is stored, not computed

A diagonal or triangular matrix does not store the zeros outside its structure, so they stay
zero even against `inf` or `nan`, where NumPy computes `0 * inf = nan`:

```pycon
>>> pc.diag([1.0, 2.0]) * np.inf
DiagonalMatrix([[inf,  0.],
                [ 0., inf]], dtype=float64)
>>> D = pc.diag([1.0, 2.0])
>>> X = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
>>> X[0, 1] = np.inf
>>> D.dot(X)
DenseMatrix([[ 1., inf],
             [ 6.,  8.]], dtype=float64)
```

In NumPy `np.diag([1.0, 2.0]) * np.inf` has `nan` off the diagonal, and the product has `nan`
at the bottom right (`2 * 4 + 0 * inf`). The same holds for complex products: a structural
zero is `0 + 0j` against `inf + 0j`, where NumPy's `(0 + 0j) * (inf + 0j)` is `nan + nanj`. A
zero that is stored, such as a `False` in a causal matrix, follows NumPy.

A zero block (`None` in [`pc.block`](../docs/functions/pycauset.block.md), `None` or `0` in a
[`pc.matrix`](../docs/functions/pycauset.matrix.md) grid) is structural all through: a
product, an element-wise product or a scalar product with it is 0 there, `inf` and `nan`
included, so `pc.block([[A, None], [None, B]]) @ x` with an `inf` in `x` is `A @ x[:n]` on the
first rows (NumPy's `np.block` with zeros gives `nan` on every row of that block). A zero block
from `pc.zeros` is stored and follows NumPy.

The same holds for any identity scaled by 0, which is how a zero block is held:
`(pc.identity(3) * 0) @ [1, inf, 2]` is `[0, 0, 0]` and `(pc.identity(3) * 0) * np.inf` is all
0, where NumPy's `np.eye(3) * 0` gives `nan` on the diagonal. Division is not a product and
follows NumPy: `U / 0` is `nan` on a zero block (`0 / 0`), while `U * np.inf` is 0 there.

## Linear algebra

* **Single-precision input is solved in single precision**
  ([`pc.solve`](../docs/functions/pycauset.solve.md),
  [`pc.inv`](../docs/functions/pycauset.inv.md),
  [`pc.eigh`](../docs/functions/pycauset.eigh.md),
  [`pc.svd`](../docs/functions/pycauset.svd.md) and the others): `float16` and `float32` in
  `float32`, `complex64` (NumPy's complex64) in `complex64`. NumPy computes in double and rounds the result, so its
  `float32` results are closer to the exact ones. Convert first, `A.astype("float64")`, for
  NumPy's digits.
* **`eig` and `eigvals` always return complex values and vectors**, where NumPy returns
  `float64` when every eigenvalue is real. Take `np.asarray(w).real` when you know they are;
  [`pc.eigh`](../docs/functions/pycauset.eigh.md) and
  [`pc.eigvalsh`](../docs/functions/pycauset.eigvalsh.md) give real eigenvalues.
* **[`pc.lstsq`](../docs/functions/pycauset.lstsq.md) returns the solution only**, NumPy's
  `lstsq(a, b)[0]`, without the residuals, rank and singular values.

```pycon
>>> w = pc.eigvals(pc.matrix([ [2.0, 1.0], [0.0, 3.0] ]))
>>> w
DenseVector([2.+0.j, 3.+0.j], dtype=complex128)
>>> np.asarray(w).real
array([2., 3.])
```

## Vectors

A vector is NumPy's 1-D array here too: it has no orientation, so `v.T` is `v` and `v @ w.T`
is the inner product. The outer product is `pc.outer(v, w)`, a row `v.reshape(1, -1)`. (Until
2026-12-22 `v.T` was a `(1, n)` row vector and `v @ w.T` the outer product: such code now gets
the inner product.)

```pycon
>>> v = pc.vector([1.0, 2.0])
>>> w = pc.vector([3.0, 4.0])
>>> v.dot(w.T)
11.0
>>> pc.outer(v, w)
DenseMatrix([[3., 4.],
             [6., 8.]], dtype=float64)
```

Two smaller points: `M.dtype` is a string naming the dtype, not a `numpy.dtype`, and
[`pc.zeros`](../docs/functions/pycauset.zeros.md), [`pc.ones`](../docs/functions/pycauset.ones.md)
and [`pc.empty`](../docs/functions/pycauset.empty.md) take `dtype` only as a keyword.

## Edge cases

These matter only when the last digit, the sign of a zero or an `inf` does.

* **Signs of zero** can differ from NumPy's. A structural zero (an element the class does not
  store: a triangle's empty part, a diagonal matrix's off-diagonal) is `+0.0` under every view
  and through every route (export, `M[i, j]`, copies, save / load): `(-T)[1, 0]` is `+0.0` where
  NumPy's `-t` gives `-0.0`, so `1 / (-T)` is `+inf` there. An antisymmetric matrix reads `-0.0`
  below a stored `0.0`. A Hermitian matrix stores a real diagonal, and its views read the imaginary part there by
  their own rule: `+0.0` for `H` and `H.H`, `-0.0` for `H.T` and `H.conj()`. NumPy gives `+0.0`
  for `h` and `h.T` and `-0.0` for `h.conj()` and `h.conj().T`, so `H.T` and `H.H` read the
  opposite sign from NumPy, and so can `H` where NumPy's arithmetic gives `-0.0` (`S * S` of a
  skew-Hermitian `S` is Hermitian). On a negative real diagonal value, a function with a branch cut there (`sqrt`, `log`, `**`) then gives
  the conjugate of NumPy's value: `sqrt(S * S)[0, 0]` is `2j` where NumPy's is `-2j`.
  The values compare equal; only `np.signbit` and `1 / x` tell, and the branch-cut functions above.
* **Float sums** ([`pc.sum`](../docs/functions/pycauset.sum.md), `mean`, `trace`) add in another
  order than NumPy's, so they can differ in the last digits, as NumPy's own pairwise sum differs
  from the exact one.
* **Single-precision products past the float32 range** can give `-inf` where NumPy gives `nan`.
  [`pc.norm`](../docs/functions/pycauset.norm.md) of single-precision input sums in double, so
  `norm([3e19, 4e19])` is 5e19 where NumPy gives `inf`.
* **A Hermitian matrix's diagonal stays real** through element-wise math as through a real
  factor: with `H[0, 0] = inf`, `pc.expm1(H)[0, 0]` is `inf + 0j` where NumPy's complex `expm1`
  gives `inf + nan j`.
* **[`pc.qr`](../docs/functions/pycauset.qr.md) of a complex matrix** can give a row of R (and
  the matching column of Q) of the opposite sign to NumPy's; `Q.dot(R)` is the same.
* **Casting `nan`, `inf` or an out-of-range float to an integer dtype** is platform dependent
  in NumPy; PyCauset matches NumPy on x86. Storing `inf` or `nan` into an integer element
  raises (`OverflowError` for `inf`, `ValueError` for `nan`).
* **`np.reciprocal` of an integer 0** is 0 in PyCauset, as `x // 0` is. NumPy converts
  `1.0 / 0` to the integer type, which on x86 gives the most negative int32 or int64 and 0 for
  the narrower types.

## See also

- [[guides/Value Bounds|Value Bounds]]: integer results
- [[guides/Matrix Guide|Matrix Guide]]
- [[guides/Numpy Integration|NumPy Integration]]
- [[guides/Linear Algebra Operations|Linear Algebra Operations]]
- [[internals/DType System|DType System]]
