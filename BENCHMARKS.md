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
| `python benchmarks/causal.py [--n N ...] [--eig-n N ...]` | the R1 causal-set workloads (order and counting, the Pauli-Jordan matrix and its spectrum) against the best NumPy / SciPy route |

Every script imports pycauset before NumPy and refuses to run otherwise (NumPy's own timings are
otherwise skewed by its spinning BLAS threads, Performance Guide).

Ratios are `numpy_time / pycauset_time`: above 1 means PyCauset is faster. Compare runs on
the same machine only; BLAS timings differ a lot between machines and OpenBLAS builds.

## Causal-set workloads (R1)

`python benchmarks/causal.py --n 2000 8000 20000 --eig-n 1000 3000` on Windows 11, i9-10850K
(10 cores, AVX2), 32 GB, MSVC build, NumPy 2.4.0 with its OpenBLAS, 2026-12-04. Order rows:
a causal set sprinkled into the 4D Minkowski diamond. Pauli-Jordan rows: iD = (i/2)(C - C^T)
of a 2D sprinkle. Ratio = NumPy time / PyCauset time; best of 3 (eigensolvers: one run).

| operation | n = 2000 | n = 8000 | n = 20,000 | NumPy route |
|---|---|---|---|---|
| sprinkle | 129x | 290x | 341x | rejection sampling, blocked broadcast |
| relation count (Myrheim-Meyer's input) | 1.9x | 24x | 24x | `count_nonzero` on bool |
| links | 84x | 317x | 528x | float32 sgemm, mask |
| `C @ C` (interval sizes) | 20x | 36x | 37x | float32 sgemm |
| `C @ C @ C` (3-chains) | 14x | 16x | 12x | float64 dgemm (counts pass 2^24) |
| future sizes (row sums) | 14x | 42x | 49x | `sum(axis=1)` on bool |
| longest chain / layers | 22-26x | 132-143x | 214-231x | loop of vector ops |

| Pauli-Jordan | n = 1000 | n = 3000 | NumPy route |
|---|---|---|---|
| build iD (a view over C's bits) | 238x | 1631x | dense complex128 |
| build iD, stored (packed antisymmetric) | 17x | 15x | dense complex128 |
| iD @ v | 2.1x | 11x | dense complex128 gemv |
| eigvalsh, complex128 / complex64 | 1.45x / 1.80x | 1.18x / 2.41x | `np.linalg.eigvalsh` |
| eigh, complex128 / complex64 | 1.25x / 1.65x | 1.06x / 2.33x | `np.linalg.eigh` |
| eigvals_skew (all) | 1.40x | 1.16x | `np.linalg.eigvalsh(iD)` |
| top 20 eigenvalues (Krylov on the bits) | 2.8x | 17x | `scipy.sparse.linalg.eigsh`, dense iD |

Where the ratios are near 1, both sides run the same LAPACK routine (`?heevd`): PyCauset's
full Pauli-Jordan spectrum is at NumPy's speed, not beyond it. (On this machine NumPy's
complex64 solve is no faster than its complex128 one, which makes the complex64 ratios look
better than the routine is.) A real skew-symmetric solver (iD is i times a real
antisymmetric matrix) is the planned step past it (review/R1.md).

The same command on Linux: a 4-core cloud VM (Intel Sapphire Rapids, AVX-512, 15 GB), GCC 13
build, NumPy 2.5.3 with its OpenBLAS, 2026-12-04.

| operation | n = 2000 | n = 8000 | n = 20,000 |
|---|---|---|---|
| sprinkle | 92x | 255x | 328x |
| relation count (Myrheim-Meyer's input) | 3.5x | 28x | 28x |
| links | 85x | 162x | 230x |
| `C @ C` (interval sizes) | 9.4x | 19x | 19x |
| `C @ C @ C` (3-chains) | 8.3x | 13x | 12x |
| future sizes (row sums) | 3.1x | 9.5x | 14x |
| longest chain / layers | 12-16x | 14-19x | 28-30x |

| Pauli-Jordan | n = 1000 | n = 3000 |
|---|---|---|
| build iD (a view over C's bits) | 309x | 2020x |
| build iD, stored (packed antisymmetric) | 4.5x | 11x |
| iD @ v | 0.4-0.7x | 2.7x |
| eigvalsh, complex128 / complex64 | 0.88-0.97x / 2.1x | 0.92-1.02x / 1.8-2.2x |
| eigh, complex128 / complex64 | 1.03x / 1.82x | 1.02x / 1.82x |
| eigvals_skew (all) | 0.85-0.88x | 0.91-0.96x |
| top 20 eigenvalues (Krylov on the bits) | 1.9x | 2.9x |

Ranges are repeated runs. Four of the 42 rows are below NumPy here. The full complex128
spectrum is the same LAPACK routine on both sides: within a few percent either way
(`eigvalsh` 95.6 ms against 92.9 at n = 1000, best of 4), and `eigvals_skew` 5-15% behind
it. `iD @ v` at n = 1000 is the one row NumPy wins clearly: its threaded AVX-512 gemv on a
16 MB matrix that sits in the cores' caches takes 0.2 ms, the product over C's bits 0.35-0.45;
from n = 3000 the bits are ahead.

## Bigger than RAM (R1)

`python benchmarks/out_of_core.py --n 1000000 --ops sprinkle relations future chain layers topk`
on the machine above (32 GB RAM, 26 GB available at the start; files on the internal Samsung
970 EVO NVMe, rated 3.4 GB/s sequential read), 2026-12-04. A 4D Minkowski diamond of
n = 1,000,000: the causal matrix is a 58.2 GiB file, about twice the RAM. "Private" is the
process's own peak memory; the matrix lives in the file and the system's file cache.

| operation | seconds | private GB | result |
|---|---|---|---|
| sprinkle (writes the causal matrix) | 198 | 0.85 | 58.2 GiB file |
| relation count (Myrheim-Meyer dimension 4.001) | 26 | 0.83 | number |
| future sizes (row sums) | 24 | 0.85 | vector, RAM |
| longest chain (height 69) | 29 | 0.83 | indices |
| layers | 29 | 0.85 | index lists |
| top 10 Pauli-Jordan eigenvalues (Krylov on the bits) | 747 | 1.58 | values |

Every operation after the sprinkle reads the whole file once per pass. The first ~15.8 GiB of
the file stay in memory between passes (the resident part, sized from the available memory:
documentation/internals/Out of Core.md); the rest comes from the disk at ~2.0 GB/s, the most
a file mapping gives on this drive. The eigenvalues take 31 such passes of ~24 s (one product
of iD with a vector each; Krylov subspace m = 30, the default). On 2026-12-03, before the
resident part and with m = 21: 31-36 s a pass, 36 passes, 1,137 s. The disk is still the
limit: in RAM the same product kernel processes ~7 GB of bits per second. Ways to fewer bytes
per result, after R1 (review/R1.md): explicit reads instead of the mapping (the drive gives
3.45 GB/s) and a block eigensolver (several vectors per pass).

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
  (`causal.py`, below).
- **Structure:** identity and diagonal products, inverses and determinants are O(N) or
  O(1); triangular, symmetric and antisymmetric matrices store about half the elements; a
  lazy `C + C.T` is never written out.
- **Past RAM:** NumPy holds every array in RAM (a float64 matrix on a 16 GB machine stops
  near 46,000 x 46,000). PyCauset memory-maps matrices above its threshold to disk and
  streams matmul and element-wise operations tile by tile (`bench_ram.py`: a 1.07 GB matrix
  with a 256 MB budget).
