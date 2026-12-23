# Lazy evaluation

PyCauset sometimes returns a result before computing it, so that it can skip work you never
need. It keeps the recipe (the operands and the operation) and does the work when something
first needs the values. The result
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

The results above would be the same if the product had been computed on the line
`P = B.dot(B)`; only the time each line takes would differ.

## Why it pays

* **Work skipped.** `P.dot(x)` for a vector `x` is answered as `B.dot(B.dot(x))`, two
  matrix-vector products costing $n^2$ operations each, where the product itself costs $n^3$.
  For n = 10,000 that is a few hundred million operations instead of a trillion.
  [`pc.sum`](../docs/functions/pycauset.sum.md) and [`pc.trace`](../docs/functions/pycauset.trace.md)
  of a product are $n^2$ as well.
* **Memory saved.** A matrix scaled by 2, its transpose or its negative is a view (below): it
  reads the original's data as it goes, so making it takes no time and no memory.
* **Bits kept as bits.** A causal matrix (the 0/1 order matrix of a causal set,
  [[guides/Causal Sets|Causal Sets]]) stores one bit per pair, and `C - C.T` is read from those
  bits. Written out as a dense float64 matrix it would take 128 times as much memory.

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
| reading an element `P[i, j]` or a window `P[:4]` of a product that is one BLAS call (2mkn below about 2 x 10^11: square up to about 4,600) | `P.dot(x)` with a vector `x` |
| reading many elements, or a window over most of `P`, of a larger product (it runs in blocks: the first few elements and a small window compute only the blocks they touch) | [`pc.diagonal(P)`](../docs/functions/pycauset.diagonal.md) (rows of A times columns of B) |
| [`pc.save`](../docs/functions/pycauset.save.md), `np.asarray(P)` | [`pc.sum(P)`](../docs/functions/pycauset.sum.md), [`pc.trace(P)`](../docs/functions/pycauset.trace.md) |
| element-wise comparisons and quotients (`P > 0`, `P / P`) | `2 * P`, `-P`, `P.T`, `P + P`, `P * P` (they wait too) |
| [`pc.solve`](../docs/functions/pycauset.solve.md), [`pc.det`](../docs/functions/pycauset.det.md), [`pc.eigh`](../docs/functions/pycauset.eigh.md) and the other solvers | `P.shape`, `P.dtype`, `P.is_lazy` |

## Views

A view stores a factor or a flag and reads the data of the matrix it came from:

| expression | what it is |
|---|---|
| `s * A`, `A * s`, `-A` | `A` times the factor `s` (a factor of `A`'s kind: a complex factor of a real matrix writes out a copy) |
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

## What waits and what does not

| waits until read | computed at once |
|---|---|
| a large product of float or complex matrices, `A.dot(B)` | a small product (under 65,536 elements), products of integer or structured matrices |
| `s * A`, `-A`, `A.T`, `A.H`, `A.conj()` (the views above) | quotients and comparisons between matrices, and sums of two different classes |
| a large sum, difference or element-wise product `A + B`, `A - B`, `A * B` of dense, triangular, symmetric, antisymmetric or Hermitian matrices of one class (a causal `C + 2 * C`): its product with a vector is `A @ v + B @ v` | sums inside `A += B` (written into `A`) |
| `C - C.T`, `C + C.T` and their multiples, for a causal matrix `C` | solves, inverses, determinants, factorisations, eigenvalues |
| `C.dot(C)` of a large causal matrix; `A.astype(...)` of a large matrix to a float or complex type (a converted view) | `A.copy()`, `A.astype(...)` to an integer, bool or float16 type |

A chain of float products, `A.dot(B).dot(M)`, waits as a whole, so its product with a vector
is three matrix-vector products. Chains of causal matrices are the exception. `C.dot(C)` waits, but a longer chain such as
`C.dot(C).dot(C)` is computed as soon as it is written, because the integer type of its counts
depends on the values. To multiply such a chain by a vector cheaply, write
`C.dot(C.dot(C.dot(v)))`.

### Causal matrices

The matrices of interest for a causal set ([[guides/Causal Sets|Causal Sets]]) are built from
its causal matrix `C`, which is stored as one bit per pair. `C - C.T` is read from those bits instead of
being written out, and the eigenvalue functions given `k` need only its products with vectors,
so they never write it out at all. For a million events, written out as float64 it would take
8 TB:

```pycon
>>> c = pc.spacetime.MinkowskiDiamond(2).sprinkle(300, seed=1)
>>> pc.eigvals(c.C - c.C.T, k=2)
DenseVector([0.+127.10522114j, 0.-127.10522114j], dtype=complex_float64)
```

## Forcing evaluation

[`pc.materialize(A)`](../docs/functions/pycauset.materialize.md) returns `A` with its elements
stored: a pending product computed, a view written out. The values do not change.

```pycon
>>> D = c.C - c.C.T
>>> D.is_lazy
True
>>> E = pc.materialize(D)
>>> E.is_lazy
False
>>> E[0, 2] == D[0, 2]
True
```

You rarely need it, because every operation and every element read uses views and pending
results directly, at the same speed. Use it to choose the line where the work is done (to time
it, or before a save), or to hand a stored matrix to code that needs one.

### Timing an operation fairly

Because the work moves, a stopwatch around one line can measure the wrong thing. Timing
`A.dot(B)` of two large matrices measures only the bookkeeping, so time
[`pc.materialize(A.dot(B))`](../docs/functions/pycauset.materialize.md) to measure the product. Time a whole pipeline when that is what you
care about. PyCauset remembers results such as a determinant, so a second
[`pc.det(A)`](../docs/functions/pycauset.det.md) is only a lookup; to time the computation, call
it on a fresh `A.copy()`. [[guides/howto/Time an Operation|Time an Operation]]
shows it.

## Remembered results

A determinant of a large matrix takes a long time. PyCauset remembers the answer with the matrix
and answers the next [`pc.det`](../docs/functions/pycauset.det.md) of that matrix from memory, until the matrix changes:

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

The second call is a lookup, and the write discarded everything PyCauset had remembered about `A`, so the third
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

Laziness never changes a result: a result that waited has the class, dtype and values it would
have had if computed at once (floating point can differ in the last digit, the same way on
every run). Writing into a matrix never changes a view or product made from it earlier. An
error, such as a shape mismatch, is raised by the line that asked for the result, not by a
later line that reads it. There is no switch to turn laziness off;
[`pc.materialize`](../docs/functions/pycauset.materialize.md) does the work on the line you choose.

## See also

- [[docs/functions/pycauset.materialize.md|pycauset.materialize]]
- [[docs/classes/matrix/pycauset.MatrixBase.md|MatrixBase]] (`is_lazy`, `.T`, `.H`, `.conj()`)
- [[guides/Performance Guide|Performance Guide]]
- [[guides/Advanced Usage|Advanced Usage]]: IO traces show which kernels ran
- [[guides/Storage and Memory|Storage and Memory]]: RAM, files, and the progress line
- [[guides/Pauli-Jordan|The Pauli-Jordan Matrix]]: the causal-matrix views at work
- [[guides/Differences from NumPy|Differences from NumPy]]
- [[internals/Architecture|Architecture]]: how bit views and pending products are built
