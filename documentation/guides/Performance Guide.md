# Performance Guide

This page is about making PyCauset code fast. Most of the speed comes from three choices you
already make: the structure of a matrix, its dtype, and how you ask for a result. The settings
come second.

## Choose the structure

The class of a matrix decides what an operation costs. Build a matrix in the class it is, and
operations keep it there. A diagonal matrix ([`pc.diag`](../docs/functions/pycauset.diag.md))
stores its diagonal, so its determinant and inverse are one pass over n numbers, and the
inverse is diagonal again:

```pycon
>>> import pycauset as pc
>>> D = pc.diag([1.0, 2.0, 4.0])
>>> pc.inv(D)
DiagonalMatrix([[1.  , 0.  , 0.  ],
                [0.  , 0.5 , 0.  ],
                [0.  , 0.  , 0.25]], dtype=float64)
```

* A symmetric matrix belongs in a
  [`SymmetricMatrix`](../docs/classes/matrix/pycauset.SymmetricMatrix.md) (made by
  [`pc.symmetric`](../docs/functions/pycauset.symmetric.md)): it stores half the elements, and
  [`pc.eigh`](../docs/functions/pycauset.eigh.md) reads it directly. A Hermitian one belongs in
  a [`HermitianMatrix`](../docs/classes/matrix/pycauset.HermitianMatrix.md).
* A triangular system goes to
  [`pc.solve_triangular`](../docs/functions/pycauset.solve_triangular.md): one triangular
  solve, no LU.
* A matrix of 0 and 1 above the diagonal, such as the causal matrix of a causal set, belongs in
  [`pc.causal_matrix`](../docs/functions/pycauset.causal_matrix.md): one bit per pair above the diagonal,
  about 16 times less than a NumPy bool array and 128 times less than float64, so every pass over it reads that
  much less. `C - C.T` and `C + C.T` of it take no memory of their own.

[[guides/Matrix Guide|Matrix Guide]] lists the classes and what each stores. To see which kernel
ran for a call, use an IO trace ([[guides/Advanced Usage|Advanced Usage]], "IO traces").

## Choose the dtype

| dtype | use it for |
|---|---|
| float64, complex128 | the defaults, as in NumPy |
| float32, complex64 | half the memory and half the bytes every pass reads; LAPACK runs in single precision |
| integers, bool | exact results that never wrap around: a sum that does not fit in int8 is int16 |
| unsigned integers, float16, `complex_float16` | storing data compactly. Unsigned integers cost the same as signed ones. float16 and `complex_float16` products and solvers run in float32 and complex64 (a product takes about 2x the float32 time), so compute in float32 or float64 when speed matters. |

[[guides/howto/Choose a dtype|Choose a dtype]] says which to pick, and
[[guides/Value Bounds|Value Bounds]] explains how integer results get their dtype.

## How fast, compared with NumPy

Dense float64 at N = 1024, on a 4-vCPU Linux machine
([BENCHMARKS.md](https://github.com/BrorH/pycauset/blob/main/BENCHMARKS.md) has every row and
how it was measured). The ratio is NumPy's time over PyCauset's: above 1, PyCauset is faster.

| operation | NumPy | PyCauset | ratio |
|---|---|---|---|
| `A.dot(B)` | 7.2-10 ms | 7.3 ms | 1.0-1.4x |
| `A + B` | 0.9-1.2 ms | 0.3 ms | 2.7-4.2x |
| [`solve`](../docs/functions/pycauset.solve.md) | 50 ms | 27 ms | 1.8-1.9x |
| [`inv`](../docs/functions/pycauset.inv.md) | 39 ms | 25 ms | 1.6x |
| [`cholesky`](../docs/functions/pycauset.cholesky.md) | 23 ms | 5.9-6.5 ms | 3.6-3.9x |
| [`eigh`](../docs/functions/pycauset.eigh.md) | 113 ms | 93 ms | 1.2x |

Both use OpenBLAS (separate copies of it), so the dense LAPACK rows are close. The gap is wide
where structure helps. The figure shows PyCauset's speedup over NumPy on causal-set workloads at
n = 20,000, each against the fastest route NumPy offers:

![PyCauset over NumPy on causal-set workloads, n = 20,000](../docs/assets/figures/causal_speedups.png)

## Let laziness work for you

A product like `A.dot(B)` of large matrices is not computed when you write it, only when you
read it, and some operations never need all of it: the trace of a product needs only its
diagonal ([[guides/Lazy Evaluation|Lazy Evaluation]]). To make the most of it:

* **Multiply chains by vectors, not by each other.** `A.dot(B).dot(M).dot(x)` is computed
  from the right, as three matrix-vector products; computing `A.dot(B).dot(M)` first and
  keeping it is two full matrix products. The result is the same either way.
* **Ask for the number, not the matrix.** [`pc.sum(A.dot(B))`](../docs/functions/pycauset.sum.md) and [`pc.trace(A.dot(B))`](../docs/functions/pycauset.trace.md) cost $n^2$
  where the product costs $n^3$.
* **Ask for the top of a spectrum when that is what you need.** The eigenvalue functions
  called with `k` only multiply by vectors; without `k` they build the dense matrix, which takes
  $n^3$ time and $n^2$ memory.
* **Name a view once and reuse it.** With `K = 0.5 * C`, `K - K.T` stays a view over the bits
  of `C`. Written as `0.5 * C - (0.5 * C).T`, the two halves are separate objects, PyCauset
  cannot tell they are the same, and the result is computed in full.
* **Leave views as views.** [`pc.materialize`](../docs/functions/pycauset.materialize.md) computes
  a view into a matrix of its own. It does not make later reads faster, and it costs the
  memory of the stored matrix.

To time code fairly, see [[guides/howto/Time an Operation|Time an Operation]].

## Threads

Import pycauset and numpy in either order. NumPy brings its own copy of the OpenBLAS library,
and by default its idle threads keep spinning for about 0.1 s after each call, which slows the
PyCauset call next to them. `import pycauset` shortens that spin to about 0.1 ms for every
OpenBLAS in the process, NumPy's too, whichever was imported first (Linux; on Windows the
threads do not spin).

By default PyCauset uses every core.
[`pc.set_num_threads(n)`](../docs/functions/pycauset.set_num_threads.md) sets the number; more
threads than the machine has only warn and add nothing. The setting, the environment variables that
give the default, and the use of several Python threads are in
[[guides/Advanced Usage|Advanced Usage]], "Threads".

## Memory and disk

A matrix that does not fit in the free RAM, less the memory reserve, lives in a file, and an operation on it runs at the speed of the disk, so
the number of passes over the file is what costs. [[guides/Storage and Memory|Storage and
Memory]] explains where an object lives and the settings. The times for a causal set of a
million events are in BENCHMARKS.md, "Bigger than RAM".

## Things to avoid

* **Element-by-element loops in Python.** `A[i, j]` is a Python call, and a loop over n^2
  elements spends its time in Python, not in the engine. Use whole-matrix operations, slicing,
  or `np.asarray(A)` once.
* **Converting back and forth with NumPy inside a loop.** Each `np.asarray(A)` copies the matrix
  (and computes a pending one).
* **Full spectra or inverses you do not need.** [`pc.solve(A, b)`](../docs/functions/pycauset.solve.md)
  instead of [`pc.inv(A).dot(b)`](../docs/functions/pycauset.inv.md); `k=` on the eigensolvers for the top of a spectrum.
* **Building in NumPy what PyCauset can build.**
  [`pc.causal_matrix`](../docs/functions/pycauset.causal_matrix.md),
  [`pc.causet`](../docs/functions/pycauset.causet.md), `C + C.T` and
  [`pc.identity`](../docs/functions/pycauset.identity.md) cost a fraction of the dense array they
  replace.

On CPUs with AVX-512, some small operations on matrices around 1,000 x 1,000 are slower than
NumPy's; BENCHMARKS.md lists them.

## See also

- [[guides/Lazy Evaluation|Lazy Evaluation]]: where time is spent, and timing fairly
- [[guides/Storage and Memory|Storage and Memory]]: RAM, files and the memory settings
- [[guides/Advanced Usage|Advanced Usage]]: every tuning setting in one place
- [[guides/Matrix Guide|Matrix Guide]]: the structure classes
- [[docs/functions/pycauset.set_num_threads.md|pycauset.set_num_threads]]
- [[internals/Compute Architecture|Compute Architecture]]: the kernels and the LAPACK calls
- [[internals/Out of Core.md|Out of Core]]
