# Performance Guide

This page is about making PyCauset code fast: what the engine is quick at, what costs more than
it looks, and the few settings that matter. Most of the speed comes from choices you already
make (the structure of a matrix, its dtype, the operations you chain); the settings come second.

PyCauset runs on the CPU. Three kinds of code do the work:

* **PyCauset's own kernels**, on its own thread pool: element-wise arithmetic, comparisons,
  reductions, every bit-matrix kernel (`C @ C`, `C @ v`, relation counts), the packed
  symmetric and triangular products, the causal-set algorithms.
* **OpenBLAS and LAPACK** (the `scipy-openblas64` build): dense products, solves,
  factorizations, eigen and singular value problems, in the operand's precision.
* **Structure rules** that skip work altogether: an identity's determinant and inverse need
  no pass, a diagonal determinant is a product of n numbers, a lazy `C - C.T` is never written out
  ([[guides/Lazy Evaluation|Lazy Evaluation]]).

## How fast, compared with NumPy

Dense float64 at N = 1024 (`benchmarks/parity.py` on a 4-vCPU Linux machine, 2026-12-04;
[BENCHMARKS.md](https://github.com/BrorH/pycauset/blob/main/BENCHMARKS.md), "Current numbers";
ratio = NumPy time / PyCauset time, above 1 means PyCauset is faster):

| operation | NumPy | PyCauset | ratio |
|---|---|---|---|
| `A @ B` | 7.2-10 ms | 7.3 ms | 1.0-1.4x |
| `A + B`, `A * B` | 0.9-1.2 ms | 0.3 ms | 2.7-4.2x |
| `solve` (general matrix, matrix right-hand side) | 50 ms | 27 ms | 1.8-1.9x |
| `inv` | 39 ms | 25 ms | 1.6x |
| `det` (positive definite) / `slogdet` (general) | 15 / 16-18 ms | 9.0 / 10-11.5 ms | 1.5-1.7x |
| `cholesky` | 23 ms | 5.9-6.5 ms | 3.6-3.9x |
| `eigh` / `eigvalsh` | 113 / 47-49 ms | 93 / 41-43 ms | 1.2x / 1.1x |
| `qr` | 120 ms | 105 ms | 1.15x |
| `svd` / values only | 395 / 216-220 ms | 350 / 205-215 ms | 1.1x / 1.0x |
| `eig` (n = 512) | 196 ms | 194-197 ms | 1.0x |
| `dot` (10^6 float64) | 0.04 ms | 0.1 ms | 0.40-0.48x |
| export to / import from NumPy | 0.6 / 0.6 ms | 0.2-0.3 ms | 2.0-3.4x |

Both sides call the same OpenBLAS, so the LAPACK rows are close; PyCauset is ahead where it
calls LAPACK column-major on its row-major buffers (no transposed copies in and out), uses its
own recursive LU, and keeps BLAS threads from sleeping between the many small calls of a
factorization. `dot` is the one slower row: it sums in fixed blocks so that the result does not
depend on the thread count.

Where structure helps, the gap is not a percentage. The causal-set workloads at n = 20,000,
against the fastest route NumPy offers for each (float32 BLAS for `C @ C`, `count_nonzero` on a
bool array for the relation count, and so on):

![PyCauset over NumPy on causal-set workloads, n = 20,000](../docs/assets/figures/causal_speedups.png)

The numbers are BENCHMARKS.md, "Causal-set workloads (R1)", on a 10-core Windows PC (i9-10850K),
drawn by `tools/figures/causal_speedups.py`. They come from three things NumPy does not have:

* **One bit per relation.** A causal matrix is 8x smaller than a NumPy bool array and 64x
  smaller than float64, so a pass over it reads 8 to 64 times fewer bytes. `C @ C` adds packed
  bit rows, `C @ v` visits the set bits, and `pc.sum(C)` counts bits with popcount.
* **Exact integers through BLAS.** Integer products run through float64 BLAS whenever the values
  provably fit (about 50x faster than an integer kernel), and powers such as
  `matrix_power(C, 3)` sum in int32 while the counts provably fit.
* **Results that are never built.** `C + C.T` and `C - C.T` are read from `C`'s bits; the
  top-k eigensolvers multiply them by vectors without writing them out.

## Choose the structure

The class of a matrix decides what an operation costs. Build a matrix in the class it is, and
operations keep it there:

```python
import numpy as np
import pycauset as pc

C = pc.causal_matrix(4000, seed=7)      # a bit-packed strictly upper triangle: 1 MB
print(pc.sum(C))                         # 3997417 relations, counted from the bits

v = pc.ones(4000)
pc.set_io_trace(True)
w = pc.matmul(C, v)
print(pc.last_io_trace("matmul")["kernels"])   # ['cpu.matvec.bit']: reads the set bits
pc.set_io_trace(False)

I = pc.identity(4000)                    # stores nothing per element
print(pc.det(I), type(pc.inv(I)).__name__)   # 1.0 IdentityMatrix
Dg = pc.diag(pc.asarray(np.arange(1.0, 5.0)))
print(type(Dg).__name__, pc.det(Dg))         # DiagonalMatrix 24.0
```

* A symmetric matrix in a `SymmetricMatrix` (or `pc.symmetric`) stores half the elements and
  `eigh` reads it directly. A Hermitian one belongs in a `HermitianMatrix`.
* Triangular systems go to `solve_triangular` (one triangular solve, no LU).
* `C + C.T` and `0.5 * (C - C.T)` built from the causal matrix cost nothing; the same matrices
  built from NumPy arrays cost n^2 elements each.

[[guides/Matrix Guide|Matrix Guide]] lists the classes and what each stores.

## Choose the dtype

* **float64** and **complex128** are the defaults, as in NumPy. **float32** and **complex64**
  halve the memory and the bytes every pass reads, and LAPACK runs in single precision
  (single stays single, as in NumPy).
* **Integer and bool** results are exact and never wrap: a sum that does not fit int8 is
  int16. Value bounds keep dtypes small without overflow
  ([[guides/Value Bounds|Value Bounds]]).
* The **storage dtypes** (unsigned integers, float16, complex32) save memory but compute
  through a wider type, as NumPy's float16 does, and are often below NumPy's speed.
  Use them to store data, and compute in the fast dtypes.

## Let laziness work for you

A pending product, a scaled view or a closure costs nothing until read, and some operations
never need to read it all ([[guides/Lazy Evaluation|Lazy Evaluation]]). What keeps it cheap:

* Multiply chains by vectors, not by each other: `(A @ B @ M) @ x` is three matrix-vector
  products; computing `A @ B @ M` first is two n x n x n products. For path counts write
  `C @ (C @ (C @ v))`: a chain of causal matrices is computed when formed.
* Ask for the number, not the matrix: `pc.sum(C @ C)` and `pc.trace(A @ B)` are O(n^2).
* Ask for the top of a spectrum when that is what you need: `pc.eigvalsh(iD, k=10)` multiplies
  by vectors; `pc.eigvalsh(iD)` builds the dense matrix for LAPACK, O(n^3) time and n^2 memory.
  At n = 3,000 the top 10 eigenpairs of the Pauli-Jordan matrix are 925x faster than every
  eigenpair with NumPy (BENCHMARKS.md, Windows table).
* Keep one object: `K = 0.5 * C; K - K.T` is a view over `C`'s bits, `0.5 * C - (0.5 * C).T`
  builds two objects and is computed densely.
* Leave views as views. `pc.materialize` is for repeated single-element reads, not for speed in
  general: every kernel reads a view at full speed.

When you time code, time what you mean: [[guides/Lazy Evaluation|Lazy Evaluation]], "Timing an
operation fairly".

## Threads

By default PyCauset's own kernels use every CPU the process may run on (its affinity mask, so
a container's or `taskset`'s limit counts), and OpenBLAS the physical cores among them: a
core's second hardware thread slows OpenBLAS's factorizations down. `pc.set_num_threads(n)` sets
PyCauset's count to `n` and OpenBLAS's to `n` or the physical cores, whichever is fewer (more
oversubscribes the CPUs: on a 10-core / 20-thread CPU `qr` at n = 1500 took 5.6 s on 20 threads
against 0.19 s on 16). `OPENBLAS_NUM_THREADS` or `OMP_NUM_THREADS`, when set, give the
default instead (one thread per rank in an MPI or Slurm job).

```python
before = pc.get_num_threads()
pc.set_num_threads(4)          # PyCauset and its BLAS: 4 threads
pc.set_num_threads(before)
```

Long operations release Python's GIL, so other Python threads run meanwhile
([[guides/Advanced Usage|Advanced Usage]], "Using PyCauset from several Python threads").

### Import pycauset before numpy

NumPy brings its own OpenBLAS. Each BLAS keeps its threads spinning for a while after a call
(OpenBLAS: about 0.1 s), and the spinning threads of one starve the next call of the other:
alternating NumPy and PyCauset calls ran up to 3x slower, and PyCauset's BLAS / LAPACK calls next
to NumPy's spinning threads up to 50x slower (the Frobenius norm of a 1024 x 1024 matrix 32 ms
instead of 0.7 ms; a 384 x 384 product 4-12 ms instead of 1.1 ms).

`import pycauset` therefore sets `OPENBLAS_THREAD_TIMEOUT=18` before any BLAS loads (a value you
set yourself is kept): threads spin about 0.1 ms after a call, long enough to stay awake inside
one factorization, too short to starve anyone. NumPy's OpenBLAS reads the variable when NumPy is
first imported, so **import pycauset before numpy**, or export `OPENBLAS_THREAD_TIMEOUT=18` in
your shell. `pc._numpy_imported_first` tells whether this process got the order wrong; PyCauset
does not warn about it (NumPy is often imported first by another package).

## Memory and disk

Matrices live in RAM up to the memory threshold (1 GiB by default) and in memory-mapped files
above it, or when free RAM is short; operations work on the mapped files and the operating system
pages them in and out. In RAM, an operation runs at the speed of memory; from a file, at the
speed of the disk. A causal set of 10^6 elements (a 58.2 GiB file on a 32 GB machine, an NVMe
drive rated 3.4 GB/s) took, on the 10-core Windows PC of BENCHMARKS.md, "Bigger than RAM":

| operation | seconds |
|---|---|
| sprinkle (writes the causal matrix) | 198-242 |
| relation count, future sizes, longest chain, layers | 18-23 each (one pass over the file) |
| top 10 Pauli-Jordan eigenvalues, block eigensolver | 344 (15 passes) |

Each pass reads the whole file, so out of core the number of passes is the cost. PyCauset's
long scans read the file directly (about 20 reads in flight) and the block eigensolver
multiplies 4 vectors per pass. A drive that slows itself down when hot (a bare NVMe without a
heatsink did, after two minutes at full rate) limits long runs more than the CPU does.

The settings (threshold, backing directory, memory reserve) and what happens near the limits are
in [[guides/Storage and Memory|Storage and Memory]].

## Things to avoid

* **Element-by-element loops in Python.** `A[i, j]` is as fast as NumPy's (10,000 reads in
  0.9 ms), but each is a Python call, and a loop over n^2 elements spends its time in Python,
  not in the engine. Use whole-matrix operations, slicing, or `np.asarray(A)` once.
* **Converting back and forth with NumPy inside a loop.** Each `np.asarray(A)` copies the matrix
  (and computes a pending one).
* **Full spectra or inverses you do not need.** `solve(A, b)` instead of `inv(A) @ b`;
  `k=` on the eigensolvers for the top of a spectrum.
* **Building in NumPy what PyCauset can build.** `pc.causal_matrix`, `pc.causet`, `C + C.T`,
  `pc.identity` and the structured classes cost a fraction of the dense array they replace.
* **More threads than the machine has** (`set_num_threads(n)` above its hardware threads):
  it warns, adds no parallelism, and makes every loop shorter than `n` run on one thread.

## CPUs with AVX-512

On recent Intel server chips and AMD from Zen 4, NumPy and its OpenBLAS use 512-bit instructions
and PyCauset's own kernels stop at AVX2 (except the popcount of dense bit-matrix products). A few
operations on matrices around 1,000 x 1,000 run at a fifth to a half of NumPy's speed there:
matrix-vector products of the packed classes (symmetric, triangular), comparisons, `~`, `outer`,
`max` / `min` of int8 and bool data, and norms of a scaled matrix. The packed matrix-vector
products are ahead again from n = 2,000 (real) to 4,000 (complex64). AVX-512 kernels are planned
after Release 1.

## See also

- [[guides/Lazy Evaluation|Lazy Evaluation]]: where time is spent, and timing fairly
- [[guides/Storage and Memory|Storage and Memory]]: RAM, files and the memory settings
- [[guides/Advanced Usage|Advanced Usage]]: every tuning knob in one place
- [[guides/Matrix Guide|Matrix Guide]]: the structure classes
- [[docs/functions/pycauset.set_num_threads.md|pycauset.set_num_threads]]
- [[internals/Compute Architecture|Compute Architecture]]: the kernels and the LAPACK calls
- [[internals/Out of Core.md|Out of Core]]
