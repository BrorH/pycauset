# Lazy evaluation

PyCauset sometimes returns a result before it has computed it. It keeps the recipe, meaning the
operands and the operation, and does the work when something first needs the values. The result
is the same class, dtype, shape and values as the computed one, so you never write different code
for it. What changes is when the work is done, and that is what this page is about.

## A first look

```pycon
>>> import pycauset as pc
>>> B = pc.ones((300, 300))
>>> P = B.dot(B)
>>> P.is_lazy
True
```

`P` is a [`DenseMatrix`](../docs/classes/matrix/pycauset.DenseMatrix.md) whose elements are not
there yet ([`is_lazy`](../docs/classes/matrix/pycauset.MatrixBase.md) says so). `B @ B` is the
same product as `B.dot(B)`. Some questions about `P` need none of its elements:

```pycon
>>> x = pc.ones(300)
>>> P.dot(x)[0]
90000.0
>>> pc.trace(P)
90000.0
>>> P.is_lazy
True
```

Asking for an element computes the product, once:

```pycon
>>> P[0, 0]
300.0
>>> P.is_lazy
False
```

Nothing above would change if the product had been computed on the line `P = B.dot(B)`; only
the time each line takes would.

## Why it pays

* **Whole passes saved.** `P.dot(x)` is answered as two matrix-vector products, `B.dot(B.dot(x))`,
  which costs n^2 operations where the product costs n^3. [`pc.sum`](../docs/functions/pycauset.sum.md)
  and [`pc.trace`](../docs/functions/pycauset.trace.md) of a product are n^2 as well.
* **Nothing written that is only read once.** A matrix scaled by 2, its transpose or its
  negative is a view: it reads the original's data and applies the factor or the transposition
  as it is read. Creating it takes no time and no memory.
* **Causal matrices.** A causal matrix stores one bit per pair of events, and `C - C.T` is read
  from those bits. Written out as float64 it would take 8 bytes per element, 64 times as much.

## Where the time goes

Laziness moves time from the line that asks for a result to the line that first needs its
values. Usually you do not notice. Sometimes you do: you build a big product and scale it, both
lines are instant, and the line after them is slow:

```pycon
>>> P = B.dot(B)
>>> S = 2 * P
>>> S[0, 0]
600.0
>>> P.is_lazy
False
```

Reading `S[0, 0]` is the first thing that needs elements, so it computes the product, and `P`
keeps the result. [`pc.save`](../docs/functions/pycauset.save.md) does the same: it is the first
operation that needs every element, so it takes the time the product should have taken. The
total is the same as computing at once; only its place moved.

What computes a pending product, and what does not:

| computes it | does not |
|---|---|
| reading an element, `P[i, j]` | `P.dot(x)` with a vector `x` |
| [`pc.save`](../docs/functions/pycauset.save.md), `np.asarray(P)` | [`pc.sum(P)`](../docs/functions/pycauset.sum.md), [`pc.trace(P)`](../docs/functions/pycauset.trace.md) |
| element-wise operations (`P + P`, `P > 0`) | `2 * P`, `-P`, `P.T` |
| [`pc.solve`](../docs/functions/pycauset.solve.md), [`pc.det`](../docs/functions/pycauset.det.md), [`pc.eigh`](../docs/functions/pycauset.eigh.md) and the other solvers | `P.shape`, `P.dtype`, `P.is_lazy` |

An element of a product of integer matrices, such as the path counts of a causal matrix below,
is cheap to read on its own and leaves the product pending.

## Views

A view stores a factor or a flag and reads the data of the matrix it came from:

| expression | what it is |
|---|---|
| `s * A`, `A * s`, `-A` | `A` times the factor `s` |
| `A.T` | the transpose |
| `A.H` | the conjugate transpose |
| `A.conj()` | the complex conjugate |
| `A[i:j, k:l]` | a slice, read in place |

A view reads the data of `A` as it was when the view was made: if you then write into `A`, the
write is made on a copy and the view keeps the old values. This differs from NumPy, where `a.T`
follows later writes to `a` ([[guides/Differences from NumPy|Differences from NumPy]]).

```pycon
>>> M = pc.matrix([ [4.0, 1.0], [2.0, 3.0] ])
>>> V = 2 * M
>>> M[0, 0] = 100.0
>>> V[0, 0]
8.0
```

Views fold: `2 * (3 * A)` stores one factor, 6. A factor that would overflow the dtype gives a
wider result instead of wrapping around ([[guides/Value Bounds|Value Bounds]]), and that result is
computed rather than lazy.

## Views of a causal matrix

On a causal matrix `C` the views `C + C.T` (the comparability matrix), `C - C.T` and their
multiples are read from the bits of `C`:

```pycon
>>> C = pc.causet(5, seed=1).C
>>> C
TriangularMatrix([[0, 0, 1, 1, 1],
                  [0, 0, 1, 0, 1],
                  [0, 0, 0, 0, 1],
                  [0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0]], dtype=bool)
>>> D = C - C.T
>>> D
AntiSymmetricMatrix([[ 0,  0,  1,  1,  1],
                     [ 0,  0,  1,  0,  1],
                     [-1, -1,  0,  0,  1],
                     [-1,  0,  0,  0,  0],
                     [-1, -1, -1,  0,  0]], dtype=int8)
>>> D.is_lazy
True
>>> (0.5 * D).is_lazy
True
```

The products of such a view with a vector read the bits directly, so the eigensolvers that ask
only for the top few eigenvalues never build the matrix. These are
[`pc.eigvals_arnoldi`](../docs/functions/pycauset.eigvals_arnoldi.md) and
[`pc.eigh`](../docs/functions/pycauset.eigh.md),
[`pc.eigvalsh`](../docs/functions/pycauset.eigvalsh.md),
[`pc.eig`](../docs/functions/pycauset.eig.md) and
[`pc.eigvals`](../docs/functions/pycauset.eigvals.md) called with `k`:

```pycon
>>> c = pc.causet(300, seed=1)
>>> w = pc.eigvals(c.C - c.C.T, k=3)
>>> len(w)
3
```

Without `k` the same solvers need the whole matrix for LAPACK, so they write it out first.
[`pc.eigvals_skew`](../docs/functions/pycauset.eigvals_skew.md) and
[`pc.eig_skew`](../docs/functions/pycauset.eig_skew.md) always do. The
[[guides/Performance Guide|Performance Guide]] has timings.

## Products

`A.dot(B)` of float32, float64, complex64 or complex128 dense matrices, and `C.dot(C)` of a causal
matrix (its entries count the events between two events), return a pending result when the
result has at least 65,536 elements. Smaller products are computed at once, because the
bookkeeping would cost more.

```pycon
>>> C = c.C
>>> K = C.dot(C)
>>> K.is_lazy
True
>>> K[0, 299]
273
>>> pc.sum(K)
814679
>>> K.is_lazy
True
```

`K[x, y]` is one row of `C` against one column, so reading it leaves `K` pending. `pc.sum(K)` is
the number of chains of three events, `x < z < y`, and is computed from the row and column sums
of `C` without forming `C.dot(C)`.

What else a pending product saves:

* A chain of float products, `A.dot(B).dot(M)`, is kept as a recipe too, so its product with a
  vector `x` is three matrix-vector products.
* A chain of causal matrices, `C.dot(C).dot(C)`, is computed when it is formed, because its
  integer dtype depends on the exact counts. For its product with a vector, write
  `C.dot(C.dot(C.dot(v)))`:

  ```pycon
  >>> v = pc.ones(300)
  >>> C.dot(C.dot(C.dot(v)))[0]
  731550.0
  ```

* `(2 * A.dot(B)).T.dot(x)` is computed as `B.T.dot(A.T.dot(2 * x))`: views of a product are
  seen through.

A shape mismatch is raised by `A.dot(B)` itself, not by the line that reads it later.

## What is not lazy

* Element-wise arithmetic between matrices (`A + B`), comparisons, and element-wise functions:
  one pass that writes the result is cheaper than recomputing on every read.
* Products of integer dense matrices, of the structured classes, and small products.
* Solves, inverses, determinants, decompositions and eigenproblems. They return stored results
  and remember them (see [Remembered results](#remembered-results)).
* `A.copy()` and `A.astype(...)`.
* `A + A.T` and `A - A.T` of an ordinary stored matrix: they return a
  [`SymmetricMatrix`](../docs/classes/matrix/pycauset.SymmetricMatrix.md) or an
  [`AntiSymmetricMatrix`](../docs/classes/matrix/pycauset.AntiSymmetricMatrix.md), written in one
  pass.

## Forcing evaluation

[`pc.materialize(A)`](../docs/functions/pycauset.materialize.md) returns `A` with its elements
stored: a pending product computed, a view written out. The values do not change.

```pycon
>>> E = pc.materialize(D)
>>> E.is_lazy
False
>>> E[0, 2] == D[0, 2]
True
```

You rarely need it, because every operation reads views and pending results directly. It pays
when you will read single elements of a view very many times: each read of a view applies the
factor again, and a stored matrix does not.

### Timing an operation fairly

Because the work moves, a stopwatch around one line can measure the wrong thing. Timing
`A.dot(B)` of two large matrices measures only the bookkeeping, so time
`pc.materialize(A.dot(B))` to measure the product. Time a whole pipeline when that is what you
care about. A second `pc.det(A)` is a lookup, so time a cold one on `A.copy()`. [[guides/howto/Time an Operation|Time an Operation]]
shows it.

## Remembered results

A determinant of a large matrix takes a long time. PyCauset remembers the answer with the matrix
and answers the next `pc.det` of that matrix from memory, until the matrix changes:

```pycon
>>> A = pc.ones((300, 300)) + pc.identity(300)
>>> round(pc.det(A), 6)
301.0
>>> round(pc.det(A), 6)
301.0
>>> A[0, 0] = 5.0
>>> round(pc.det(A), 6)
1201.0
```

The second call is a lookup, and the write forgot everything remembered about `A`, so the third
is computed again.

* Results of the expensive operations are remembered: determinants
  ([`pc.det`](../docs/functions/pycauset.det.md), [`pc.slogdet`](../docs/functions/pycauset.slogdet.md)),
  inverses ([`pc.inv`](../docs/functions/pycauset.inv.md)), eigenvalues and eigenvectors,
  singular values, and the factors of the factorisations.
* A view such as `A.T` or `2 * A` derives its answer from the one remembered for `A`.
* `A.copy()` starts with nothing remembered.
* [`pc.save`](../docs/functions/pycauset.save.md) writes the remembered values into the file and
  [`pc.load`](../docs/functions/pycauset.load.md) brings them back
  ([[guides/Saving and Loading Data|Saving and Loading Data]]).

Remembered results are always correct for the current values, and there is no setting to turn
them off.

## Guarantees

* **Same class, dtype and values as computing at once.** Integer results are exact and do not
  wrap around.
* **Floating point can differ in the last digit, the same way on every run.** A scaled view folds
  its factors into one, and a reordered product rounds differently from computing the product
  first. [[guides/Differences from NumPy|Differences from NumPy]] has the details.
* **No aliasing.** Writing into a matrix never changes a view or product made from it earlier.
* **Errors come from the line that asked.** A shape mismatch, an unsupported dtype or an integer
  overflow is raised by the line that built the result, not by a later line that reads it.
* **A saved file never depends on another.** A view or a pending product is saved as its values
  ([[guides/The PyCauset File Format|The PyCauset File Format]]).

Laziness has no switch: it never changes a result, and `pc.materialize` puts the work on a
particular line when you want that.

## See also

- [[docs/functions/pycauset.materialize.md|pycauset.materialize]]
- [[docs/classes/matrix/pycauset.MatrixBase.md|MatrixBase]] (`is_lazy`, `.T`, `.H`, `.conj()`)
- [[guides/Performance Guide|Performance Guide]]
- [[guides/Advanced Usage|Advanced Usage]]: IO traces show which kernels ran
- [[guides/Storage and Memory|Storage and Memory]]: RAM, files, and the progress line
- [[guides/Pauli-Jordan|The Pauli-Jordan Matrix]]: the causal-matrix views at work
- [[guides/Differences from NumPy|Differences from NumPy]]
- [[internals/Architecture|Architecture]]: how bit views and pending products are built
