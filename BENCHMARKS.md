# PyCauset Benchmarks

PyCauset against NumPy, measured. Speed work is review Phase 6; until it lands, these
numbers are the honest state, not a goal.

## How to measure

| Command | What it measures |
|---|---|
| `python benchmarks/parity.py` | headline dense float64 ops at N = 1024 (CI runs it, report-only) |
| `python -m tests.atlas.timing [op ...]` | every op x dtype x structure x view against NumPy; writes `review/atlas/TIMING.md` |
| `python benchmarks/parity.py` I/O rows | import from / export to NumPy, `save`, `load` + a full read |
| `python benchmarks/bench_ram.py` | a matrix larger than the RAM budget, file-backed (measures anonymous and file memory) |
| `python benchmarks/scenario_benchmarks.py [--n N]` | causal-set workloads against NumPy's int64 and float32-BLAS routes |

Every script imports pycauset before NumPy and refuses to run otherwise (NumPy's own timings are
otherwise skewed by its spinning BLAS threads, Performance Guide).

Ratios are `numpy_time / pycauset_time`: above 1 means PyCauset is faster. Compare runs on
the same machine only; BLAS timings differ a lot between machines and OpenBLAS builds.

## Current numbers

4-vCPU Linux container, system OpenBLAS 0.3.26 (NumPy 2.x with its bundled OpenBLAS
0.3.34), float64, N = 1024 (n = 512 for `eig`), best of 4, 2026-11-27, PyCauset imported
first. `benchmarks/parity.py` (2026-11-28, session 10: 9 of its 12 rows at or above 0.90x; below:
`dot` 0.44x, `save` 0.81x, `matmul` 0.85-1.2x between runs).

| op | NumPy | PyCauset | ratio |
|---|---|---|---|
| `A @ B` | 7.5 ms | 8.1 ms | 0.90-0.93x |
| `A + B`, `A * B` | 1.3 ms | 0.45 ms | 2.7-3.2x |
| `dot` (10^6 float64) | 0.05-0.1 ms | 0.2 ms | 0.36-0.5x (fixed-block sums: thread-count independent) |
| export to NumPy | 0.6 ms | 0.7 ms | 0.96x |
| import from NumPy (`pc.matrix(ndarray)`) | 0.6 ms | 0.3 ms | 2.2x (2048^2: 4.5 vs 3-5 ms) |
| `save` (both fsync'd) / `load` + a full read | 8.4 / 1.4 ms | 9.9 / 0.3 ms | 0.81-0.85x / 4.4x (`save` is crash-safe: staging file, rename, directory fsync; NumPy doing the same takes 13.7 ms against PyCauset's 15.4 ms, NumPy's plain save 11.2 ms) |
| `solve` (matrix right-hand side) | 16 ms | 9.4 ms | 1.7x |
| `solve` (vector) | 17 ms | 11 ms | 1.6x |
| `inv` | 40 ms | 25 ms | 1.6x |
| `determinant` / `slogdet` | 15-17 ms | 8.5-9.6 ms | 1.8x |
| `cholesky` | 26 ms | 11 ms | 2.4x |
| `eigh` / `eigvalsh` | 110 / 49 ms | 115 / 47 ms | 0.96-1.05x |
| `qr` | 126 ms | 123 ms | 1.0x |
| `svd` / values only | 436 / 219 ms | 343 / 166 ms | 1.3x |
| `pinv`, `matrix_rank` | 425 / 181 ms | 354 / 145 ms | 1.2x |
| `eig` (n = 512) | 207 ms | 211 ms | 1.0x |
| `lstsq` (vector) | 253 ms | 210 ms | 1.2x |

Across the whole operation atlas (`review/atlas/TIMING.md`: every op x dtype x structure x
view, 11,598 cells) 4,533 cells are below 0.9x, down from 8,445 at the start of this round and
6,057 before the last passes (bulk reads of structured, transposed and bit storage, chunked sums,
unit-vector dot, structured and symmetric matvec, element-wise rows without copies, tiled
bitwise reads, inlined scalar arithmetic, vector views). What is left is mostly
per-call overhead on small and O(1) operations (`trace`: ~2 us of Python layers per call),
structured division, complex32 (software float16 conversions, as in NumPy's float16), and
small structured matrix-vector products. The 87 remaining error cells are intended raises (singular
systems, integer overflow, non-positive-definite input). The derived-value cache is off for
timing (a repeated determinant of the same matrix is otherwise a lookup).

Two fixes got the LAPACK operations here from 0.5-0.7x (review F-108): LAPACK is called
column-major on the row-major buffers (LAPACKE's row-major interface transposed every
operand in and out), and OpenBLAS threads spin for about 0.1 ms after a call instead of
going to sleep at once (`OPENBLAS_THREAD_TIMEOUT=18`; factorizations are many small BLAS
calls, and waking the threads for each one cost 2x). Small operations elsewhere in the
atlas timing are still below parity (per-call overhead).

## Where PyCauset is ahead by construction

- **Causal (bit) matrices:** one bit per relation, 8x smaller than a NumPy `bool` array and
  64x smaller than float64. `C @ C` adds packed bit rows and `C @ v` visits the set bits
  (`scenario_benchmarks.py`: at n = 2000, `C @ C` 6 ms against NumPy's float32 BLAS 25 ms;
  at n = 256 about even, where per-call costs dominate).
- **Structure:** identity and diagonal products, inverses and determinants are O(N) or
  O(1); triangular, symmetric and antisymmetric matrices store about half the elements; a
  lazy `C + C.T` is never written out.
- **Past RAM:** NumPy holds every array in RAM (a float64 matrix on a 16 GB machine stops
  near 46,000 x 46,000). PyCauset memory-maps matrices above its threshold to disk and
  streams matmul and element-wise operations tile by tile (`bench_ram.py`: a 1.07 GB matrix
  with a 256 MB budget).
