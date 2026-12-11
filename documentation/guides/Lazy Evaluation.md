# Lazy evaluation

Some PyCauset operations return their result before computing its elements. `A @ B` of two
large float matrices comes back in microseconds; `0.5 * (C - C.T)` of a causal matrix comes back
without allocating anything. The elements are computed when something reads them, and often
nothing ever needs all of them: a matrix-vector product, a sum or a trace can be answered from
the recipe instead.

The rule that governs all of it: **a lazy result is indistinguishable from the computed one,
except in time and memory.** It has the same class, dtype, shape, values, errors and file
format. You never have to write different code for it. What changes is *when* the work happens,
and that is what this page is about.

## A first look

```python
import numpy as np
import pycauset as pc

rng = np.random.default_rng(0)
A = pc.asarray(rng.standard_normal((1000, 1000)))
x = pc.asarray(rng.standard_normal(1000))

P = A @ A                                   # returns at once
print(type(P).__name__, P.shape, P.dtype)   # DenseMatrix (1000, 1000) float64
print(P.is_lazy)                            # True: nothing computed yet

y = P @ x                  # computed as A @ (A @ x): two matrix-vector products
print(round(pc.trace(P), 6))   # -943.566893  (row i of A against column i of A)
print(P.is_lazy)               # True: still no n x n x n product

print(round(P[0, 0], 6))   # -27.847363: reading an element computes the product
print(P.is_lazy)           # False: from now on P is an ordinary stored matrix
```

`P` was a `DenseMatrix` all along. Nothing in the code above would change if PyCauset computed
the product on the line `P = A @ A`; only the time each line takes would.

## Why PyCauset is lazy

Three things pay for it, and all three grow with n.

* **Memory.** `C - C.T` of a causal matrix is an antisymmetric matrix of 0, 1 and -1. Written
  out as float64 it takes 8 bytes per element; read from `C`'s bits it takes nothing beyond the
  bits `C` already holds. The Pauli-Jordan operator `0.5j * (C - C.T)` of a 2,000-element causal
  set is 0.26 MB as a view over `C` and 32 MB as a packed complex matrix. At n = 100,000 the
  bits are 0.6 GB and the float64 matrix is 80 GB: the difference between fitting in RAM and
  not.
* **Whole passes saved.** `(A @ B) @ x` as two matrix-vector products costs O(n^2) instead of
  the O(n^3) of the product. `pc.sum(C @ C)`, the number of 2-chains of a causal set, is two
  bit row/column sums instead of a matrix product. The iterative eigensolvers multiply a matrix
  by vectors hundreds of times, and for a causal closure each of those products reads the bits
  directly.
* **Views for free.** `2 * A`, `-A`, `A.T`, `A.H`, `A.conj()` and slices share `A`'s storage and
  cost O(1). The factor or the transposition is applied inside whatever kernel reads them next,
  at no extra pass. On a matrix that lives in a 50 GB file this is the difference between an
  instant and a minute of disk writes.

## Where the time goes

Laziness moves time from the line that asks for a result to the line that first needs its
values. Most of the time you never notice. Sometimes you do: you build a big product, scale it,
and the scaling and the product are instant, and then `pc.save` takes the time the product
should have taken. The save did not get slow; it is the first operation that needed every
element of the product, so it computed it.

```python
import os
import tempfile
import time

A = pc.asarray(rng.standard_normal((1500, 1500)))

t0 = time.perf_counter()
P = A @ A            # pending: the operands are kept, nothing is computed
B = 2 * P            # a view of P with the factor 2
t1 = time.perf_counter()
with tempfile.TemporaryDirectory() as d:
    pc.save(B, os.path.join(d, "B.pycauset"))   # computes A @ A, then writes
t2 = time.perf_counter()
print(P.is_lazy)     # False: the save computed the product, and P keeps it
# On a 10-core Windows PC: t1 - t0 is under a millisecond, t2 - t1 about 0.05 s
```

The same program, timed line by line at n = 3,000 with the product forced on its own line
(`pc.materialize(A @ A)`, what an eager library does) and as PyCauset runs it by default:

![Eager vs lazy timeline of P = A @ A; B = 2 * P; save(B)](../docs/assets/figures/lazy_timeline.png)

The total is the same (the product is computed once either way); only its place moved. The
figure is drawn by `tools/figures/lazy_timeline.py` on a 10-core Windows PC (i9-10850K).

For a long computation the progress line names the stage, so the moved time is visible:

```
pycauset save: computing a lazy result  [#########-----------]  45%  4 s spent, ~5 s left
pycauset save: writing                  [####----------------]  21%  9 s spent, ~31 s left
```

### What computes a pending product, and what does not

| computes it (pays the product once) | reads the recipe (stays lazy) |
|---|---|
| reading a float product's element or slice `P[i, j]` | `P @ x`, `x @ P` for a vector `x` (float or complex result) |
| `pc.save`, `np.asarray(P)`, `pc.to_numpy` | `P @ X` for a narrow `X` (a few columns), when that is cheaper |
| writing into it, `P.copy()` | `pc.sum(P)`, `pc.trace(P)` |
| element-wise operations (`P + P`, `P > 0`), `pc.max`, `pc.min`, `pc.norm`, `pc.diagonal` | `2 * P`, `-P`, `P.T`, `P @ Q` of another pending product (a chain) |
| `solve`, `det`, `inv`, decompositions, every eigensolver (the top-k ones too) | `print(P)` and `repr(P)` (they read only the corners they show) |
| `pc.materialize(P)` | `P.shape`, `P.dtype`, `P.is_lazy` |

An element `K[i, j]` or a small window of an *integer* product (path counts `(C @ C)[x, y]`,
the size of one interval) is row `i` against column `j`, exact in any order, so `K` stays lazy.
After 64 such reads of the same product it is computed. A float product computes the whole
product at its first element read, because a sum in another order could differ in the last bit
from the stored product read later.

## What is lazy

### Views: O(1), sharing the source's storage

| expression | what is stored |
|---|---|
| `k * A`, `A * k`, `-A` (every dtype but bool, every structure, vectors too) | the factor `k`; `A`'s storage is shared |
| `A / k` for `k` a power of two (float dtypes) | the factor `1/k` (exact) |
| `A.T`, `A.H`, `A.conj()` | a flag on `A`'s storage |
| slices `A[i:j, k:l]` | an offset into `A`'s storage (`is_lazy` is False: the stored elements are read in place) |

Chains fold: `2 * (3 * A)` stores one factor, 6. An integer factor on an integer matrix is a
view in its dtype when the values fit; otherwise the result widens and is computed (PyCauset
does not wrap: [[guides/Value Bounds|Value Bounds]]). A factor that changes the dtype (`2.5 * A`
of an int32 matrix is float64) is computed, except on a causal matrix (below). `-A` of an
unsigned matrix is computed into the next wider signed dtype.

`A / k` for any other `k` is computed element by element: `A * (1/k)` is not the correctly
rounded quotient (`49 / 49` would be `0.9999999999999999`), and division gives NumPy's values.

### Views of a causal matrix: computed from its bits

A causal matrix `C` stores one bit per pair. These results keep only those bits and compute
each element from them on read:

| expression | class, dtype |
|---|---|
| `k * C`, `C / k` (`2 * C`, `300 * C`, `0.5 * C`, the retarded propagator of a 2D causal set) | `TriangularMatrix`, the smallest integer dtype that holds `k` (int8, int16, ...), or float64 |
| `C + C.T` (the comparability matrix), `C - C.T`, and their multiples (`0.5 * (C - C.T)`, `0.5j * (C - C.T)`) | `SymmetricMatrix` / `AntiSymmetricMatrix`, int8 or the factor's dtype |
| `K - K.T` for `K = k * C` (one object `K`; `0.5 * C - (0.5 * C).T` builds two and is computed) | `AntiSymmetricMatrix` |
| `C + c * I`, `C - c * I`, `c * I - C` (`I - C`, whose inverse counts chains), with `I = pc.identity(n)` | `TriangularMatrix` |

```python
C = pc.causal_matrix(2000, seed=1)
for M in (C + C.T, C - C.T, 0.5 * C, 0.5j * (C - C.T), pc.identity(2000) - C):
    print(type(M).__name__, M.dtype, M.is_lazy)
# SymmetricMatrix int8 True
# AntiSymmetricMatrix int8 True
# TriangularMatrix float64 True
# AntiSymmetricMatrix complex_float64 True
# TriangularMatrix float64 True
```

Their products with a vector read the bits directly, so `eigvals_arnoldi` and the top-k forms
`eigh(M, k=...)`, `eigvalsh(M, k=...)`, `eig(M, k=...)`, `eigvals(M, k=...)` never build the
matrix: the top 6 eigenvalues of `C - C.T` at n = 20,000 took about 2 s and 100 MB of
peak memory in an earlier run on the 10-core Windows PC. The
full-spectrum solvers (`eigh`, `eigvalsh`, `eigvals_skew` and `eig_skew` without `k`) call LAPACK,
which needs the n x n matrix in memory, so they write it out first. A float32 or complex vector
takes two float64 passes over the bits (its real and imaginary parts), rounded once.

Other operations on a bit view (`(C + C.T) + 1`, `C - C.T` read by `pc.max`) compute it into the
packed symmetric or antisymmetric class first, the same result as building it eagerly.

`A + A.T` and `A - A.T` of a whole stored matrix are not views, but they are recognised: one pass
writes the packed symmetric or antisymmetric result, half the memory of a dense one.

### Products: pending until read

`A @ B` of float32, float64, complex64 or complex128 dense matrices, and the path count `C @ C`
of a causal matrix, return a pending result when the result is at least 16 x 16 and 65,536
elements (smaller products are computed at once: the bookkeeping would cost more). The object
is the class the product would have (`DenseMatrix`, or the `TriangularMatrix` of path counts in
int8, int16 or int32 by n); its operands are kept, and the first operation that needs its
elements computes it once, exactly as an immediate product would have.

```python
K = C @ C                   # path counts: K[x, y] is the size of the interval between x and y
print(type(K).__name__, K.dtype, K.is_lazy)   # TriangularMatrix int16 True
print(K[0, 1999])           # 479: one row against one column
print(pc.sum(K))            # 333540797 two-chains, from C's row and column sums
print(K.is_lazy)            # True
```

What a pending product saves:

* `P @ x` and `x @ P` are two matrix-vector products. A chain `A @ B @ C` of float matrices is
  kept the same way, so `(A @ B @ C) @ x` is three. A chain of causal matrices (`C @ C @ C`) is
  computed when it is formed (its integer dtype depends on the exact counts): write
  `C @ (C @ (C @ v))` for its products with a vector.
* Views of a product and products nested in a chain are seen through:
  `(2 * (A @ B)).T @ x` is `B.T @ (A.T @ (2 * x))`, at any depth up to 8.
* `pc.matrix_power(A, k) @ x` of a float matrix is k matrix-vector products.
  (`matrix_power(C, k)` of a causal matrix is computed: its dtype depends on the counts.)
* `pc.sum(P)` is `A`'s column sums against `B`'s row sums; `pc.trace(P)` reads `A` against
  `B.T`. Both are O(n^2).

Errors that `A @ B` raises (mismatched shapes) are raised at `A @ B`, not later. Writing into `A`
after `P = A @ B` does not change `P`: the kept operands are copy-on-write.

## What is not lazy

* Element-wise arithmetic between matrices (`A + B`, `A * B`), comparisons, bitwise operations,
  element-wise functions and `A / k` for most `k`. An element-wise view would recompute on
  every read; one pass that writes the result is cheaper.
* Products of integer dense matrices and of the structured classes (symmetric, triangular,
  diagonal), and small products.
* Solves, inverses, determinants, decompositions and eigenproblems: they return stored results
  (and remember them, see the derived-value cache below).
* `.copy()` and `.astype()` of anything (a copy is a new stored matrix).

## Forcing evaluation

`pc.materialize(A)` returns `A` with its elements stored: a pending product computed, a view
written out. The values never change, and a plain stored matrix comes back as it is.

```python
D = C - C.T                  # read from C's bits
E = pc.materialize(D)        # the same values, stored: 2 MB of int8, packed
print(type(E).__name__, E.dtype, E.is_lazy, E[3, 7] == D[3, 7])   # AntiSymmetricMatrix int8 False True
print(pc.materialize(A) is A)                                     # True
```

You rarely need it. Every operation reads views and pending results directly, at kernel speed.
Call it to trade memory for speed before millions of single-element reads of a view, or to pin
down where time is spent.

### Timing an operation fairly

Because time moves, a stopwatch around one line can measure the wrong thing:

* `t = time(lambda: A @ B)` measures the bookkeeping of a pending product, microseconds.
  Time `pc.materialize(A @ B)` to measure the product itself.
* Time a whole pipeline (build, use, save) when that is what you care about: the total is the
  same as eager evaluation, or less when a consumer reads the recipe.
* A second `pc.det(A)` of the same matrix is a lookup (next section). To time a cold
  computation, run it on a fresh `A.copy()`, which starts with nothing remembered.
* Run once before timing. The first call of a session starts the thread pools and loads
  pages of the library.
* Import `pycauset` before `numpy` when you compare the two
  ([[guides/Performance Guide|Performance Guide]], "Threads").

```python
P = A @ A
t0 = time.perf_counter()
P = pc.materialize(P)            # the product itself
t1 = time.perf_counter()
d1 = pc.det(A)                   # an LU of A
t2 = time.perf_counter()
d2 = pc.det(A)                   # remembered: a lookup
t3 = time.perf_counter()
print(d1 == d2)                  # True
# 10-core Windows PC, n = 1,500: the product about 0.03 s, the first det about 0.04 s,
# the second a fraction of a millisecond
```

### Ctrl-C and progress during a forced evaluation

A pending product computed inside another operation (a save, an export, an element read) runs
like any long call: past 5 seconds it shows a progress line named after the operation that
forced it (`save: computing a lazy result`), and Ctrl-C stops it with a `KeyboardInterrupt`. An
interrupted computation leaves the product pending, not half-written: the next read starts it
again. [[guides/Storage and Memory|Storage and Memory]] ("Long calls") describes the progress
line and what Ctrl-C can and cannot interrupt.

## The derived-value cache

A determinant of a 20,000 x 20,000 matrix takes minutes. PyCauset remembers it, on the matrix's
storage, and answers the next `pc.det` of that matrix from memory, until the matrix changes.

* **What is remembered:** determinants and `slogdet`, `trace`, `sum`, `max` and `min`,
  `matrix_rank`, `cond`, the 2-norm, nuclear, 1 and inf norms (the Frobenius norm is one pass and
  is recomputed), eigenvalues and eigenvectors (`eig`, `eigh`, `eigvals`, `eigvalsh`), `svd` and
  `svdvals`, `inv`, `pinv`, and the factors of `lu`, `qr` and `cholesky`.
* **Views share it.** The record belongs to the storage, so `A.T`, `2 * A` and `-A` can derive
  their answer from `A`'s: `det(2 * A)` is `2**n * det(A)`, the eigenvalues of `2 * A` are twice
  `A`'s, and a transposition is exact. A scaled float answer derived this way can differ from a
  recomputation in the last bits (one rounding), as the guarantees below allow.
* **When it is dropped:** at every write to the storage (`A[i, j] = x`, `A.fill`, a write through
  a view), before any byte changes. A copy (`A.copy()`) starts empty.
* **Saved with the file.** `pc.save` writes the remembered values into the `.pycauset` file and
  `pc.load` brings them back, so the determinant you computed yesterday is a lookup today. They
  are only read back by the same build of PyCauset that computed them
  ([[guides/Saving and Loading Data|Saving and Loading Data]]).

```python
S = pc.asarray(rng.standard_normal((300, 300)))
d = pc.det(S)               # computed
print(pc.det(S) == d)       # True: remembered
S[0, 0] = 5.0               # a write drops everything remembered about S
print(pc.det(S) == d)       # False: computed again, for the new values
```

Only an engine computation fills the cache; nothing you assert, and no sampling or guess, ever
does. The cache is on by default and has no public switch.

## Guarantees

* **The same class, dtype and values as computing immediately.** Integer results are exact and
  do not wrap (int8 100 times 3 is int16 300). A lazily scaled float16, float32 or complex64
  matrix reads as the product rounded to its dtype, by every route: an element, a row, `max`,
  a comparison, a cast, the export.
* **Floating point can differ from step-by-step evaluation in the last digit, deterministically.**
  A factor is applied in double precision and chains fold into one factor (`(A * 0.1) * 3` is
  `A * 0.30000000000000004`, one rounding instead of two). Reordered products (`A @ (B @ x)`)
  and sums (`sum(P)` from row and column sums) round differently from computing `P` first.
  The same program gives the same bits on every run and machine for PyCauset's own kernels;
  what goes to BLAS and LAPACK (dense products, solves, decompositions) can differ in the last
  bits between thread counts and CPUs, as NumPy's does. Folding stops wherever it would change
  an overflow or underflow: `(A * 1e10) * 1e-20` of 1e300 is inf, as in NumPy, not `A * 1e-10`.
  For NumPy's exact steps, `pc.materialize` the intermediate result.
* **No aliasing.** Writing into `A` never changes an earlier `B = 2 * A`, `A.T` or `A @ A`
  (NumPy's `a.T` shares memory with `a`; PyCauset's does not: [[guides/Differences from NumPy|Differences from NumPy]]).
  Writing into a lazy result is allowed: it is stored at that point.

```python
B = 2 * A
A[0, 0] = 100.0
print(B[0, 0] == 200.0)     # False: B kept A's old value
```

* **Errors where eager raises them.** A shape mismatch, an unsupported dtype or an integer
  overflow is raised by the line that asked for the result, never by a later line that reads it.
* **Saving never makes one file depend on another.** A scaled, transposed or conjugated view is
  saved as its source's data with the view's factor and flags; a bit view and a pending product
  are computed for the save ([[guides/The PyCauset File Format|The PyCauset File Format]]).

The details of the last-digit cases (complex infinities, factors a float32 cannot hold, a factor
carried into a product) are in [[guides/Differences from NumPy|Differences from NumPy]] and
[[internals/Architecture|Architecture]].

## Inspecting it

* `A.is_lazy` is True when elements are computed on read: a factor, a transpose, conjugation, a
  bit view, a pending product. A slice with step 1 is read in place, so `A[0:2, 0:2].is_lazy` is
  False. A triangle's transpose stays flagged transposed after `materialize` (the class stores
  only upper triangles), so `pc.materialize(T.T).is_lazy` is True with its values stored.
* `pc.set_io_trace(True)` records, for each `pc.<op>(...)` call, its operands' storage and the
  kernels that ran: a pending operand's storage is `"pending"`, and `pc.matmul(P, x)` of a
  pending `P` shows two `cpu.matvec.gemv` kernels and no matrix product
  ([[guides/Advanced Usage|Advanced Usage]], "IO traces").

Laziness has no public off switch: it never changes a result, and `pc.materialize` covers the
cases where you want the work done on a particular line. (The test suite runs a second time with
the environment variable `PYCAUSET_LAZY=0`, which its `conftest.py` reads to switch the engine to
eager evaluation and check that both give the same results; the library itself does not read
it.)

## See also

- [[docs/functions/pycauset.materialize.md|pycauset.materialize]]
- [[docs/classes/matrix/pycauset.MatrixBase.md|MatrixBase]] (`is_lazy`, `.T`, `.H`, `.conj()`)
- [[guides/Performance Guide|Performance Guide]]
- [[guides/Storage and Memory|Storage and Memory]]: RAM, files, and the progress line
- [[guides/Pauli-Jordan|The Pauli-Jordan Matrix]]: the closure views at work
- [[guides/Differences from NumPy|Differences from NumPy]]
- [[internals/Architecture|Architecture]]: how bit views and pending products are built
