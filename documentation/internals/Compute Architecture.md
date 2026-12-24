# Compute Architecture

How an operation reaches a kernel. R1 runs on the CPU only; the CUDA backend is parked in
`experimental/cuda`, with the dispatch layer it needs (a device interface, a router with a
cost model, a plugin loader, a hardware profile). The core has none of it.

## The path of an operation

The whole path, from the binding through the shared layers to the kernel, is drawn in
[[internals/Architecture|the engine map]] (sections 3 and 5.3); this page lists the kernels.


- **Entry function.** Each operation has one: it resolves the result's dtype and class (the
  class from the operation's algebra) and allocates the result; the family reads views in
  place. The
  procedure is [[project/protocols/Adding Operations|Adding Operations]].
- **The kernels** (`pycauset::cpu`, declared in `include/pycauset/compute/cpu/CpuSolver.hpp`):
  free functions the entry function calls directly (there is one device, the CPU), on RAM or
  mapped storage alike, split by family:

| File | Kernels |
|---|---|
| `CpuMatmul.cpp` | dense GEMM (BLAS; a call of more than 2 x 10^10 flops and 512 rows runs as row panels, `gemm_watched`, for Ctrl-C and progress), structured and bit matmul (`popcount`) |
| `CpuLinalg.cpp` | every dense LAPACK kernel, behind one contract check (`with_lapack_input`): eigensolvers (`eigh`, `eig`), `cholesky`, `lu`, `qr`, `svd`, `solve`, `solve_triangular`, `lstsq` and the blocked triangular inverse (`triangular_inverse`: `?trtri` / `?trmm` panels) |
| `CpuSolver.cpp` | `dot`, `compute_k` |
| `CpuSolverMatvec.cpp` | matrix-vector products: the dispatch, dense BLAS gemv, bits (the rules, then the order layer's products and counts families), lazy closures, diagonals, the blocked row reader |
| `CpuMatvecPacked.cpp` | the packed matrix-vector kernel: triangular, diagonal and mirrored storage, gather and scatter in one pass (see below) |
| `CpuMatvecHalf.cpp` | float16 storage times a narrow vector, rows converted to float in L1-sized pieces |
| `CpuIterative.cpp` | `cpu::eig_topk` (`eigh` / `eig` / `eigvalsh` / `eigvals` with `k`: the structure rules, the dense route, the call of the block solver, Spectra's Arnoldi for general input in memory), `eigvals_arnoldi` and the dense skew eigensolvers (`eigvals_skew`, `eig_skew`) |
| `CpuBlockKrylov.cpp` | the block Krylov-Schur solver for symmetric and antisymmetric input and general input read past the memory (a symmetric, antisymmetric or general projection), which `eig_topk` calls, with the Ritz vectors it checks |
| `WorkEstimate.cpp` | the time estimates of single LAPACK calls for the progress line (factors learned per routine) |
| `CpuKernelsCommon.hpp` | shared helpers |

Bit matrices (a causal matrix, its links, any `DenseMatrix<bool>`) are read through the order
layer (`include/pycauset/order`, `src/order`; `documentation/internals/Order Layer.md`): a
`Relation` hands out row blocks of its bits (`StoredBits`: pointers into the storage, no copy;
out of core through a stored-rows cursor (`io::StoredRows::Cursor`), the next block read ahead; `EmbeddedPoints`: n sorted
points and their space, each block made by the space's row test, `CausalSpacetime::row_test`,
into a buffer of its own), and each family is one kernel over those blocks, whatever produced
them:

| File | Family |
|---|---|
| `order/families/Products.cpp` | bits times real or integer vectors and blocks, and the lazy closures `C +- C^T`, summed exactly on int64 digit lanes (`math/ExactSum.hpp`): the row pass, byte tables and a serial loop, chosen by size (Algorithms: "Bit matrix times a vector") |
| `order/families/Counts.cpp` | bits times a bool vector (popcounts; bit-sliced column counters) and the relation count |
| `order/families/Ranks.cpp` | chain ranks of a naturally labelled order, row blocks in label order |
| `order/families/Materialise.cpp` | a relation written out as stored bits (`TriangularMatrix<bool>`), ranges of rows in parallel: the bits of a points-backed set, built once when a family reads rows many times |
| `order/families/Sweeps.cpp` | the dominance shortcuts: for a relation with a dominance chart (2D Minkowski points), products and counts as two sweeps with a Fenwick tree, O(n w log n), plus a pair test for each pair near the light cone; the chart's margin makes its decisions the pair test's (`MinkowskiDiamond::dominance_chart`) |
| `order/families/Reduction.cpp` | the links (transitive reduction), rows on demand, with the transitivity check |
| `order/families/Closure.cpp` | the transitive closure of direct relations (the synthetic orders, poset strings) and transitive percolation's draws, rows back to front |

Kernels that need a structured, transposed, windowed or bit operand as rows read it through
the bulk reader (`math/RawRows.hpp`: stored values a tile of rows at a time, transposes
gathered by the access planner's pieces) and apply the view rule themselves; plain dense operands are read in
place. Matrix-vector products of structured matrices run over the packed storage: diagonal
directly, triangular as gathers (scatters when transposed), and the symmetric family as one
pass that gathers each stored row and scatters its mirror (real: four rows at a time, partial
buffers per thread).

## Out-of-core execution

Past RAM the products and factorizations run on the out-of-core kernels in `src/compute/ooc/`
(the tiled GEMM, the panel product, the slab LU and Cholesky), reading through the stored-rows
source; which routine uses which piece is the adoption table of
[[internals/Architecture|the engine map]]. Details: [[internals/Out of Core|Out of Core]].

## Ctrl-C and progress

A call over 2^18 operand elements runs on a worker thread watched by the calling thread
(`core/LongRun.hpp`). Loops (`ParallelFor`) and the panels of large BLAS calls (`gemm_watched`
in `CpuMatmul.cpp`, the LU's column panels in `LuFactor.hpp`, the blocked triangular inverse)
check for Ctrl-C and report progress; a single LAPACK routine runs whole, its time estimated by
`WorkEstimate.cpp`. Details: [[internals/Out of Core|Out of Core]], "Ctrl-C and progress".

## LAPACK

Factorizations and eigen problems call LAPACKE in the operand's precision (single stays
single, as in NumPy) and need the matrix in memory (the top-k eigen functions do not: see
[[internals/Algorithms|Algorithms]]). They are called **column-major on the row-major buffer**
(`?geev` excepted, below), which is the column-major transpose `A^T`, so LAPACKE never transposes
operands in and out (row-major calls did, and that cost about half of each factorization;
F-108). Each routine is chosen so that `A^T` gives `A`'s answer:

| Operation | LAPACK |
|---|---|
| `eigh`, `eigvalsh` | `?syevd` / `?heevd` on `A^T`'s upper triangle (= `A`'s lower, NumPy's `UPLO`); vectors transposed (and conjugated) once |
| `svd` | `?gesdd` on `A^T` (job `N` without vectors): its `U` and `V^H` are `A`'s `V^H` and `U` |
| `solve`, `inv` | the LU on `A^T`, then two right-sided `?trsm` and the row interchanges on `B`'s buffer (the algorithm of `?gesv`; `inv` solves `A X = I`, as NumPy does) |
| `solve` with a triangular or diagonal `A` | one right-sided `?trsm` on `B`'s buffer, no LU (`solve_triangular` in CpuLinalg.cpp) |
| `inv` of an upper triangle (not transposed, no window) | `?trtri` on a dense copy, blocked above n = 1024 into `?trmm` panels with Ctrl-C between them (`triangular_inverse`) |
| `determinant`, `slogdet` | the LU on `A^T` (`det(A^T) = det(A)`) |
| `lu` | the LU on a column-major copy (the factors of `A` itself are returned) |
| `cholesky` | `?potrf('U')` on `A^T`: `L` lands in the buffer's lower triangle |
| `qr` | `?geqrf` + `?orgqr` / `?ungqr` on a column-major copy (NumPy's routine and layout: its signs, also of zero pivots) |
| `pinv` | via `svd` (a diagonal or identity matrix: from its diagonal, as `svdvals`, `eigvalsh`, `inv`, `eigvals` and `det`) |
| `lstsq` | `?gelsd` (NumPy's routine and cutoff), on column-major copies |
| `eig`, `eigvals` | `?geev` (row-major: the transposes are small next to it) |

The LU is PyCauset's own (`src/compute/cpu/LuFactor.hpp`): the recursive algorithm of LAPACK's
`?getrf2` on OpenBLAS's `?trsm` and `?gemm`, giving `?getrf`'s factorization (the same pivot
rule, unit lower `L`, 1-based interchanges). OpenBLAS's `?getrf` runs its threaded driver with
the whole thread budget on every matrix above n = 100, and that loses to its serial one on
small matrices (n = 384 on a 10-core CPU: 4.4 ms on ten threads, 1.4 ms on one); OpenBLAS's
count is process-wide and is never changed around a call (another Python thread may be inside
OpenBLAS, and its sums are split by the count: `?gemv`, `?getrf`, `?gelsd` give other bits on
another count, so a count that followed the load would make a call's bits depend on the other
threads; catalog 698), so the factorization is split in the engine and the products pick their
threads by size. Factorizations and products from several Python threads take turns instead
(`BlasTurn`, ParallelUtils.hpp: the `Work::Cubic` calls of bindings_common.hpp, once the GIL is
let go): four threads each calling `det` of 600 x 600 with the whole budget at once were 4.5x
slower than the same calls in a row (catalog 680: OpenBLAS's workers taken four times over); in
turns they take as long as in a row. The turn is a flag under a short-held lock, not a lock held
for the call: a call of little work (below 2^24, about a 256 x 256 factorization) takes none, so
it never waits behind a long one (a 120 x 120 `det` beside three `eigvals` of 1,500 waited up to
1.7 s); a call nested in its thread's turn (a Python signal handler run by a long call's Ctrl-C
poll) runs in that turn; integer and bit products take none (no BLAS); a fork neither takes nor
waits for it (its holder may be waiting for the GIL the forking thread holds), and the child
makes a fresh one. Those calls let the GIL go by their work (rows x cols x
min(rows, cols) per operand), not their elements (catalog 681: eig of 500 x 500 kept it for
0.2 s). Triangles up to order 64 (32 for complex) are solved by a loop: `?trsm` wakes its
threads for an order of 8. Row exchanges of 4,096 elements or more go to `?laswp`, which shares
the columns among OpenBLAS's threads: after a threaded `?gemm` the block is in the worker
cores' caches, and one thread exchanging the rows fetched every cache line from another core
(a complex128 LU at n = 384 on 4 threads: 1.5 of 3.5 ms; with `?laswp` 2.8 ms in all). Only a
matrix that needs pivoting pays this: the timing atlas's dense cells are diagonally dominant
and never exchange a row. `solve` on that CPU (Windows, 2026-12-04), float64, ms (NumPy):
n = 64 0.03 (0.03), 384 1.5 (1.5), 1024 12.8 (18.3), 4096 307 (1,016).

Structure shortcuts come first: the determinant of a triangular or diagonal matrix is the
product of its diagonal, an identity's is `scale^n`, and so on.

The top-k eigen functions (`eigh` / `eig` / `eigvalsh` / `eigvals` with `k`, `eigvals_arnoldi`)
need only matrix-vector products, so they work on file-backed matrices that do not fit in RAM.

## Parallelism and SIMD

- **`ParallelFor`** (`include/pycauset/core/ParallelUtils.hpp`): a thread pool with dynamic
  chunks; threads take `range / (threads * 16)`-sized chunks from an atomic counter, so one
  thread stalled on a page fault does not hold the others. `pc.set_num_threads` caps it. An
  idle worker spins for 0.2 ms before it sleeps on the pool's condition variable (waking one
  takes ~30 us, the length of a whole parallel loop at n = 1024).
- **OpenBLAS spin** (`compute/cpu/BlasSpin.cpp`): an OpenBLAS worker spins
  `thread_timeout` cycles after a call (2^28 by default), read from `OPENBLAS_THREAD_TIMEOUT`
  once, when the library loads; `import pycauset` sets the variable to 18 first. When the
  extension loads, every OpenBLAS already in the process (a library exporting
  `openblas_get_config` under one of its four names) gets that value too: its static
  `thread_timeout` is found in its ELF symbol table and set, so NumPy's OpenBLAS, imported
  first, no longer spins ~0.1 s next to PyCauset's calls (documentation/dev/R2.md 1e). OpenBLAS has no
  public setter; its threads callback was tried and dropped (LU bypasses it). Linux only (the
  Windows server waits on events). `pc._native._blas_info()["spin"]` lists the libraries and
  their timeouts (0: the symbol was not found, the library keeps its value).
- **BLAS calls, fork and exit** (`compute/cpu/BlasGuard.cpp`, which also holds `set_num_threads` and `init_thread_budget`): OpenBLAS stops its worker
  threads before every `fork` and in its destructor at exit, and a call in flight in another
  thread then waited forever (NumPy's OpenBLAS does the same after a fork). Every
  wrapper in `Blas.hpp` marks its thread busy for the call (a per-thread flag, not a shared
  counter); a fork, and the exit before OpenBLAS's destructor, wait until no thread is busy and
  hold new calls (until the fork is done; at exit for good, except on the exiting thread).
  POSIX only: Windows has no fork and ends the other threads before unloading libraries.
- **SIMD:** dense float32 / float64 `+ - * /` have AVX2 kernels, chosen at run time
  (`cpuid`); other dtypes use compiler-vectorised loops. Bit matrices use hardware
  `popcount` (AVX-512 VPOPCNTDQ or POPCNT copies). Half-precision storage converts in spans
  (`halves_to_floats` / `floats_to_halves` in `CpuKernelsCommon.hpp`: F16C where present,
  else branch-free scalar conversions, bit for bit the same) and computes in float or double.
  The baseline build is x86-64 v1 (SSE2): every newer instruction is a `target` copy chosen
  at run time, compiled out under MSVC.
- **Lane kernels (MSVC only):** MSVC has no `target` attribute and leaves two loops that
  matter scalar, so under `_MSC_VER` they are written over SSE2 or AVX lanes with
  intrinsics (which MSVC compiles without an `/arch` switch), chosen at run time, without
  fused multiply-add: `minmax_lanes` in `Reductions.cpp` (float `min` / `max`: `MINPS` /
  `MAXPS` are the scalar loop's selects, nan handling included) and `fused_lanes` in
  `CpuMatvecPacked.cpp` (the complex packed matrix-vector product, the parts left
  interleaved; the scalar loop's values bit for bit). Neither is compiled by GCC or Clang:
  a change to them is checked by the Windows CI job.
- **Scratch buffers:** a kernel's per-tile buffer (a tile of rows read out of a structured
  operand) is a `core::PoolScratch<T>` (`core/BufferPool.hpp`), taken from the RAM buffer
  pool and returned to it, not `new[]` or a `std::vector`: the Windows heap gives the pages
  of a freed block of 128 KiB or more back to the system, and allocating, writing and
  freeing one per tile cost 33-200 us ([[internals/Memory and Data]]).

## Seeing what ran

- `pc.last_io_trace(op)`: the kernels an operation ran and its operands' storage
  ([[internals/Out of Core|Out of Core]]).
- `pc._debug_last_kernel_trace()` / `pc._debug_clear_kernel_trace()`: the engine's kernel
  log (thread-local), used by the tests and the operation atlas.

## See also

- [[internals/Out of Core|Out of Core]]
- [[internals/Memory and Data|Memory and Data]]
- [[internals/Algorithms|Algorithms]]
