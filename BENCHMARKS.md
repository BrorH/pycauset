# PyCauset Benchmarks

PyCauset against NumPy, measured. Every table names its machine, its date and the command
that produced it. Every run, of every script below, is also kept whole in the benchmark
database (next section); the tables here are summaries of chosen runs.

## The database

`benchmarks/db/` keeps every benchmark run, appended to and never rewritten: one JSON file per
run, `benchmarks/db/<machine>/<UTC time>_<commit>[-dirty]_<suite>.json`, in
[pytest-benchmark](https://pytest-benchmark.readthedocs.io/)'s run format (its
`machine_info`, `commit_info`, `datetime` and per-benchmark `stats` with every sample), so its
own `py.test-benchmark --storage benchmarks/db list` / `compare` read the database too. Each
run adds its `profile` (the conditions: a name such as `ci-batch`, threads, timer, the
environment variables that change the engine), `software` (Python, NumPy, SciPy, PyCauset and
its BLAS), the script (`suite`) and its arguments. The machine is named by its hardware and OS
(`Windows-AMD64-intel-core-i9-10850k-3.60ghz-20c`), never by host name.

- **Recording is the default.** Every script in `benchmarks/`, `python -m tests.atlas.timing`
  and `tools/speed_gate.py` save their run when they
  finish; `--no-record` skips it, `--db DIR` (or `PYCAUSET_BENCH_DB`) puts it elsewhere,
  `--profile NAME` (or `PYCAUSET_BENCH_PROFILE`) names the conditions. Commit the files with the
  work they measure. A new script records through `benchmarks/benchdb.py` (`Run.time` /
  `Run.add`, then `Run.save`).
- **The batch benchmark records itself.** Every 5 PRs merged into r2,
  `.github/workflows/batch-bench.yml` runs the speed gate (instruction counts, compared with the
  last `ci-batch` run in the database), then `narrow.py`, `parity.py`, `causal.py` and `bit_products.py`,
  and commits the runs to r2 (`[skip ci]`).
- **Reading it:** `python benchmarks/benchdb.py list | show RUN | compare OLD NEW | history NAME`
  (RUN: a file, or a unique part of its name such as a commit). Compare runs of one machine and
  profile; `extra_info.unit` says what a number is (`s`, `instructions`, `ratio`).
- **What is kept, and the rule.** Every run of a benchmark script is kept, including the quick
  and the exploratory ones: a script run is deliberate, seconds to minutes long, and a few kilobytes
  once git compresses it, and the runs nobody thought mattered are the history a later regression
  is traced through. Commit the runs with the PR they measure (a run made on uncommitted work is
  named `-dirty` and is kept too). `--no-record` is for a run whose numbers are quoted nowhere
  (a smoke test of a script); a number in this page, in TIMING*.md, in a PR description or a
  handoff comes from a committed run. Test-suite runs (pytest, ctest) are not benchmarks: their
  timings are not kept, and CI's per-PR `parity.py` on shared runners is report-only
  (`--no-record`; the batch benchmark records). `tools/check_pr_rules.py` (every PR) enforces
  what a diff can show: the database is append-only, every added run is valid, a PR that changes
  the numbers of this page or TIMING*.md adds runs (label `no-benchmark-run` for a wording
  change), and every benchmark script records through `benchdb.py`.
- **Backfilled runs** (made before the database, reconstructed on 2026-12-18) carry a `backfill`
  field naming their source: the six speed-gate counts that were still kept as CI artifacts
  (2026-12-16 to 12-18), the Windows atlas timing of 2026-12-08 (14,356 cells), and the tables
  of this page dated 2026-12-04 to 12-11 (ratios only where the table gave only ratios). Their
  `commit_info` is the commit that holds the record, not necessarily the build measured.

## How to measure

| Command | What it measures |
|---|---|
| `python benchmarks/parity.py` | headline dense float64 ops at N = 1024 (CI runs it, report-only; the batch benchmark records it) |
| `python -m tests.atlas.timing [op ...]` | every op x dtype x structure x view against NumPy; writes `documentation/dev/atlas/TIMING.md` |
| `python benchmarks/parity.py` I/O rows | import from / export to NumPy, `save`, `load` + a full read |
| `python benchmarks/bench_ram.py` | a matrix larger than the RAM budget, file-backed (measures anonymous and file memory) |
| `python benchmarks/causal.py [--n N ...] [--eig-n N ...]` | the R1 causal-set workloads (order and counting, the Pauli-Jordan matrix and its spectrum) against the best NumPy / SciPy route |
| `python benchmarks/narrow.py` | the same values one column wide, four columns wide and one row high against square and against NumPy; red when a case not named in `narrow_known.json` is over 5 times both |
| `python benchmarks/bit_products.py [--n N ...]` | bit-matrix products with float vectors (`C @ x`, `(C - C.T) @ x`, the block product) |
| `python benchmarks/out_of_core.py --dir D [--n N]` | causal sets bigger than RAM: wall time, peak memory, file sizes |
| `python benchmarks/overhead.py [--label L]` | the machine-headroom checks in normal use (element writes, a loaded file's first write, products, save, export, the skew eigensolver): run once per build, compare the medians |
| `python benchmarks/headroom.py [--causal-n N ...] [--dense-n N ...]` | heavy calls: wall time and the memory they leave the machine (lowest available, peak working set, disk writes) |
| `python tools/speed_gate.py --base-run latest ""` | instructions per call under callgrind (every dtype, bit matrices, structures, BLAS / LAPACK) against the last batch run |
| `python benchmarks/ab_sweep.py --label L [--past-ram DIR]` | everyday operations (element-wise, products, reductions, indexing, transposes, solves, eigenvalues, causal and bit matrices) at small, medium and large sizes in four dtypes, for two builds run in turns; `--past-ram` with a memory limit and the operands in files |
| `python benchmarks/linalg_room.py LABEL LIMIT_MB SLAB_MB OP [OP ...]` | dense Cholesky, solve, LU, slogdet, inv (n = 6000) and eigvalsh (n = 2500), three calls each, under a memory limit and slab size |
| `python benchmarks/benchdb.py list` | the database: every run recorded (above) |

Every script imports pycauset before NumPy (NumPy's own timings are otherwise skewed by its
spinning BLAS threads, Performance Guide); `parity.py` and `causal.py` refuse to run otherwise.

**Every run is guarded** (`benchmarks/guard.py`). The machine may slow down and stutter; it
must not freeze. A watcher process pauses (suspends) the run when the available memory or
(Windows) the commit room is under half the engine's memory reserve for 1 s, or a local disk
falls under half the disk reserve, and resumes it once there is twice that room again; only a
pause of 2 minutes (`--give-up`) ends the run. The run runs below normal priority, so the
desktop, the mouse and the audio keep their time. On Windows the run's committed memory is
also capped at the RAM less twice the reserve (the last line: an allocation past it fails
instead of paging the machine to a stop). Scripts that record into the database are guarded by `benchdb`;
any other heavy or past-the-memory run goes through `python benchmarks/guard.py -- <command>`.
(2026-12-19: a before/after comparison script that ran an old build at n = 200,000 wrote a
~320 GB temporary and froze the PC for minutes; its own watchdog waited for 30 s under 400 MB.)

Ratios are `numpy_time / pycauset_time`: above 1 means PyCauset is faster. Compare runs on
the same machine only; BLAS timings differ a lot between machines and OpenBLAS builds.

## Causal-set workloads (R1)

`python benchmarks/causal.py --n 2000 8000 20000 --eig-n 1000 3000` on Windows 11, i9-10850K
(10 cores, AVX2), 32 GB, MSVC build, NumPy 2.4.0 with its OpenBLAS, 2026-12-04. Order rows:
a causal set sprinkled into the 4D Minkowski diamond. Pauli-Jordan rows: iD = (i/2)(C - C^T)
of a 2D sprinkle. Ratio = NumPy time / PyCauset time; best of 3 (eigensolvers: one run). The
top-10 eigenpairs row was added on 2026-12-11 (`--k 10`, n up to 10,000).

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
| top 10 eigenpairs, `eigh(iD, k=10)` (2026-12-11) | 1.8x | 11x | `scipy.sparse.linalg.eigsh`, dense iD (n = 6,000: 16x, 10,000: 19x) |
| the same against every eigenpair | 39x | 925x | `np.linalg.eigh` |

Where the ratios are near 1, both sides run the same LAPACK routine (`?heevd`): PyCauset's
full Pauli-Jordan spectrum is at NumPy's speed, not beyond it. (On this machine NumPy's
complex64 solve is no faster than its complex128 one, which makes the complex64 ratios look
better than the routine is.) A real skew-symmetric solver (iD is i times a real
antisymmetric matrix) is planned after Release 1 (Roadmap).
Run again on 2026-12-05 (the 42 rows above the 2026-12-11 one: none below NumPy, geometric
mean 19.7x): every row within run-to-run variation of the table above.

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

`python benchmarks/out_of_core.py --dir <scratch directory> --n 1000000 --ops sprinkle relations future chain layers topk`
on the Windows machine above (i9-10850K, 10 cores; 32 GB RAM, 26 GB available at the start;
files on the internal Samsung 970 EVO NVMe, rated 3.4 GB/s sequential read), 2026-12-04. A 4D Minkowski diamond of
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
of iD with a vector each; the Arnoldi solver of that date, m = 30). On 2026-12-03, before the
resident part and with m = 21: 31-36 s a pass, 36 passes, 1,137 s. The disk is still the
limit: in RAM the same product kernel processes ~7 GB of bits per second.

### With explicit reads (2026-12-06)

The same command and machine after the explicit-read path (documentation/internals/Out of
Core.md, "Explicit reads"): the long scans read the file with direct reads, ~20 in flight, instead
of through the mapping. The 2026-12-04 numbers again, alone on the machine the same day: 221 / 27.4
/ 24.3 / 29.6 / 29.3 / 766 s.

| operation | seconds | private GB | disk |
|---|---|---|---|
| sprinkle | 242 | 0.88 | (writes; unchanged) |
| relation count | 22.3 | 0.93 | ~2.1 GB/s (the first read after the sprinkle: its flush included) |
| future sizes (row sums) | 18.2 | 1.25 | ~2.4 GB/s |
| longest chain | 22.9 | 0.85 | ~2.5 GB/s |
| layers | 22.9 | 0.85 | ~2.5 GB/s |
| top 10 Pauli-Jordan eigenvalues | 696-801 | 1.99 | ~2.35 GB/s, throttled 27-44% of the time |

One pass alone (the opened 62.5 GB file, a cool drive): a Pauli-Jordan product 27.3 s mapped ->
14.6 s explicit, row sums 26.8 -> 14.5 s, the disk at 2.8-3.0 GB/s. **The drive's temperature
limits long runs on this machine:** the 970 EVO (no heatsink) slows itself to ~0.6-0.9 GB/s for
minutes after about two minutes at 2.5+ GB/s, so the twelve-minute eigenvalue run (31 passes) gains
only ~10% where its passes would allow ~1.6x. The mapped route's ~1.8 GB/s stayed below that
limit. A drive with a heatsink, or one that does not throttle, keeps the full rate. The block
eigensolver below reads the file fewer times instead.

### With the block eigensolver (2026-12-07)

The same machine and set (n = 1,000,000, 4D diamond, the bits a 62.5 GB file read with direct
reads), with the block solver that `eigvals_arnoldi(0.5 * (C - C.T), 10)` and
`eigvalsh(iD, k=10)` use: 4 vectors per pass over the file, which costs about one single pass.

| operation | seconds | passes |
|---|---|---|
| top 10 Pauli-Jordan eigenvalues of `0.5 * (C - C.T)` | 344 | 15 of ~19 s, and a final check of all 10 (~55 s) |

The solver adds its basis (2m vectors of n doubles, m = 64: about 1 GB at this n) and its read
buffers (up to a quarter of the available memory) to the process memory.

### Top-k eigenpairs from a file (2026-12-11)

The same machine; a 2D sprinkle of n = 300,000, its bits in a 5.6 GB file (this fits in the
machine's RAM: a file-backed run, not a bigger-than-RAM one); iD = `0.5j * (C - C.T)`, a view.

| operation | seconds |
|---|---|
| `eigvalsh(iD, k=10)`: the 10 largest eigenvalues | 75 |
| `eigh(iD, k=10)`: the same with their eigenvectors | 78 |

Residuals 1e-14 to 3e-7, the vectors orthonormal to 8e-15. Against SciPy's `eigsh` on the dense
iD in RAM: the causal-set table above (n = 1,000-10,000).

## Current numbers

`python benchmarks/parity.py` on a 4-vCPU Linux machine (Intel Sapphire Rapids), 2026-12-04:
float64, N = 1024 (512 for `eig`), the best of 3 to 9 runs, PyCauset imported first; both
sides use OpenBLAS 0.3.34 (NumPy 2.5 its bundled copy, PyCauset the `scipy-openblas64`
package). Two runs; ratios move by about 10% between runs.

| op | NumPy | PyCauset | ratio |
|---|---|---|---|
| `A @ B` | 7.2-10 ms | 7.3 ms | 1.0-1.4x |
| `A + B`, `A * B` | 0.9-1.2 ms | 0.3 ms | 2.7-4.2x |
| `dot` (10^6 float64) | 0.04 ms | 0.1 ms | 0.40-0.48x (sums in fixed blocks: the result does not depend on the thread count) |
| export to NumPy | 0.6 ms | 0.2-0.3 ms | 2.2-3.4x |
| import from NumPy (`pc.matrix(ndarray)`) | 0.6 ms | 0.2-0.3 ms | 2.0-2.7x |
| `save` (both fsync'd) / `load` + a full read | 8.9 / 1.4 ms | 7.7-9.0 / 0.3 ms | 0.98-1.13x / 4.1-4.8x (`save` is crash-safe: staging file, rename, directory fsync) |
| `solve` (positive definite matrix, vector right-hand side) | 15 ms | 10 ms | 1.5x |
| `solve` (general matrix, matrix right-hand side) | 50 ms | 27 ms | 1.8-1.9x |
| `inv` | 39 ms | 25 ms | 1.6x |
| `det` (positive definite) / `slogdet` (general) | 15 / 16-18 ms | 9.0 / 10-11.5 ms | 1.5-1.7x |
| `cholesky` | 23 ms | 5.9-6.5 ms | 3.6-3.9x |
| `eigh` / `eigvalsh` | 113 / 47-49 ms | 93 / 41-43 ms | 1.2x / 1.1x |
| `qr` | 120 ms | 105 ms | 1.15x |
| `svd` / values only | 395 / 216-220 ms | 350 / 205-215 ms | 1.1x / 1.0x |
| `pinv`, `matrix_rank` | 400 / 201-224 ms | 364-391 / 191-222 ms | 1.0-1.1x |
| `eig` (n = 512) | 196 ms | 194-197 ms | 1.0x |
| `lstsq` (vector) | 238 ms | 234-240 ms | 1.0x |

Element access, iteration and non-contiguous imports (the same script's later rows; Windows,
i9-10850K, 2026-12-11; one run):

| op | NumPy | PyCauset | ratio |
|---|---|---|---|
| `A[i, j]`, 10,000 reads | 1.0 ms | 0.9 ms | 1.1x |
| `A[i, j] = x`, 10,000 writes | 0.9 ms | 1.0 ms | 0.9x |
| `for x in v` (10^6 elements) | 54 ms | 53 ms | 1.0x |
| `A[ix][:, ix]` (every third row and column) | 1.0 ms | 0.4 ms | 2.8x |
| import of `A.T` / of `v[::-1]` | 1.2 / 1.6 ms | 3.7 / 2.5 ms | 0.33x / 0.65x (a strided copy; NumPy's side was `np.array(x, copy=True)`, which keeps `A.T`'s Fortran order: a plain copy) |

Against the same C-contiguous copy (`np.ascontiguousarray`, `parity.py` from 2026-12-18), on the
4-vCPU Linux VM (run `20261218T134705Z_874b553b_parity` in the database): `A.T` 9.1 / 10.0 ms,
0.91x; `v[::-1]` 0.6 / 1.2 ms, 0.51x, a real gap.

Across the whole operation atlas (`documentation/dev/atlas/TIMING.md`: every op x dtype x structure x
view on the same machine; 14,356 cells timed) 2,191 cells are below 0.9x. Every fast-tier
operation's median is at or above 0.9x, and no fast-tier cell is below 0.5x except the 67
listed there that meet NumPy's AVX-512 loops (PyCauset's kernels stop at AVX2 in Release 1:
matrix-vector products of the packed classes, norms, and a few int8 / bool operations; the
Windows table, `documentation/dev/atlas/TIMING_WIN.md`, has none). Of the cells below 0.9x, 1,246 are
storage-tier dtypes (unsigned integers, float16: computed through a wider type, as
NumPy's float16 is); the 945 fast-tier ones are mostly products (`matmul`, `matrix_power`,
matrix-vector) and factorizations (`eig`, `solve`) of complex and of packed (symmetric-family,
triangular) matrices at 0.5-0.9x, and `max` / `min`. The 45 error cells are intended raises
(singular systems, integer overflow, non-positive-definite input). The derived-value cache is
off for timing (a repeated determinant of the same matrix is otherwise a lookup).

Why the LAPACK operations are ahead or level, with the same library underneath: LAPACK is
called column-major on the row-major buffers (LAPACKE's row-major interface transposes every
operand in and out); OpenBLAS's threads spin for about 0.1 ms after a call instead of going
to sleep at once (`OPENBLAS_THREAD_TIMEOUT=18`, set at import: a factorization is many small
BLAS calls); and the LU is PyCauset's own recursive one on OpenBLAS's level-3 kernels
(documentation/internals/Compute Architecture.md).

## Where PyCauset is ahead by construction

- **Causal (bit) matrices:** one bit per relation, 8x smaller than a NumPy `bool` array and
  64x smaller than float64. `C @ C` adds packed bit rows and `C @ v` visits the set bits
  (`causal.py`, above).
- **Structure:** identity and diagonal products, inverses and determinants are O(N) or
  O(1); triangular, symmetric and antisymmetric matrices store about half the elements; a
  lazy `C + C.T` is never written out.
- **Past RAM:** NumPy holds every array in RAM (a float64 matrix on a 16 GB machine stops
  near 46,000 x 46,000). PyCauset memory-maps matrices above its threshold to disk and
  its kernels work on the mapped files, the operating system paging them in and out
  (`bench_ram.py`: a 1.07 GB matrix with a 256 MB budget).
