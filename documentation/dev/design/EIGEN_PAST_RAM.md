# Eigenvalues and eigenvectors past RAM (design and baseline, 2026-12-23)

Status: **design only, draft.** Nothing here is built. The numbers are from runs of the benchmark below that were stopped before they were recorded (the session was paused, 2026-12-23 00:10 UTC): they are to be re-run, recorded in `benchmarks/db` and the GENERAL_* / FULL_TIME / RAM_SCALE placeholders filled before this note leaves draft. R2.md §0 group F lists
"the full spectrum beyond RAM (§1a, to decide)"; Bror asked (2026-12-22) for eigenvalues and
eigenvectors past RAM to be on the list, starting from a design note and a measured baseline.
SKEW_SPECTRA.md §3 already decides the Pauli-Jordan side (top-k, ChFSI, the spectral density);
this note covers every stored matrix (dense, packed symmetric, general) and the routes the
entries take today. The benchmark is `benchmarks/eigen_past_ram.py`; every number below is from
its committed runs in `benchmarks/db` (the cloud VM, 4 vCPU, 16.9 GB, one disk at about
1.1 GB/s), unless it names another source.

## 1. What each entry does past RAM today

The baseline: n = 30,000 float64, every operand a saved `.pycauset` file opened again (7.2 GB
dense, 3.6 GB packed), with `--balloon 12` holding 12 GiB of the machine (3.4 GB available:
the dense file is 2.1x the free memory, the packed one 1.06x). The operands have 8 planted,
separated eigenvalues (c = 694 ... 1,909) over white noise (its spectrum ends near 100), so a
top-k solve converges as on a matrix with a gap; pure noise, with no gap, is the scorecard's row 5
(675 s for `eigvalsh(S, k=4)` at n = 46,000, PR 224).

| call | route | time | read | passes | answer |
|---|---|---|---|---|---|
| `eigvalsh(S, k=4)` dense | block Krylov-Schur, 4 vectors a pass | 74.5 s | 76.9 GB | 10.7 | values to 1.2e-3 of c (the noise's own shift) |
| `eigh(S, k=4)` dense | the same, with vectors | 89.4 s | 98.5 GB | 13.7 | residuals 2.1e-12 |
| `eigvalsh(P, k=4)` packed | the same over stored rows | 35.9 s | 36.0 GB | 10.0 | as dense |
| `eigh(P, k=4)` packed | the same, with vectors | 46.0 s | 46.9 GB | 13.0 | residuals 2.1e-12 |
| `eigvals(A, k=4)` general | Spectra's restarted Arnoldi, 1 vector a pass | GENERAL_TIME | GENERAL_READ | GENERAL_PASSES | GENERAL_ANSWER |
| `eigvalsh(S)`, `eigh(S)`, `eigvals(A)`, `eig(A)`, `svdvals(A)`, `svd(A)` | LAPACK, the whole matrix in RAM | FULL_TIME | 0 | 0 | MemoryError before anything is written |

What this says:

1. **Top-k of a symmetric matrix past RAM works and runs at disk speed.** Every pass reads the
   file once (packed: its stored half), 10-14 passes for k = 4. The cost is the number of passes;
   the solver's own work and memory are small (2 m vectors of n: 30 MB here). Vectors cost about
   3 passes more than values (the final pairs are each multiplied afresh for the residual check,
   and the Ritz vectors are formed from the basis).
2. **Top-k of a general matrix past RAM is the slow case.** Spectra's Arnoldi multiplies one
   vector per product, and its subspace is m = max(2k + 1, 60), so one restart is about 56
   passes. In RAM this costs as much as about 50 products (0.7 s at n = 8,000); past RAM every
   product is a full read of the file, 6.4 s here. BLOCK_EIGENSOLVER.md §1 measured the same for
   the symmetric case in R1 (31 passes for 10 values at n = 10^6) and fixed it with the block
   solver; the general case never moved onto it.
3. **The full spectrum refuses up front, in 0.0 s, with the numbers** ("needs about 7.9 GB of
   RAM ... about 0 MB are free above the memory reserve ... With k ... computed out of core"):
   `lapack_cost` in CpuLinalg.cpp, one RAM route. That is the right answer while there is no
   out-of-core route: nothing is written and nothing swaps.
4. **Large k:** the basis is planned (CpuBlockKrylov.cpp `krylov_cost`: a RAM route, then a file
   route for the basis), so a basis past the room goes to a file instead of `std::bad_alloc`
   (catalog 472's fix). Its speed past RAM is not measured here (the row `eigvalsh_kbig` is in the
   benchmark; at k in the thousands each restart is k/4 passes plus O(n k^2) basis work, hours
   at this n): see §3, ChFSI.

## 2. The scale of the full spectrum

Full eigensolvers are O(n^3) flops on a matrix they must touch O(n) times. In RAM on this VM
(the `dense_in_ram` rows of the same benchmark): RAM_SCALE. At about 4/3 n^3 flops for the
tridiagonal reduction (values only) and roughly 3x that with vectors, n = 60,000 (28.8 GB, past
this machine's RAM and in the PC's) is about 2.9e14 flops for values: some 30-60 minutes on 4 cores
at full DGEMM speed, several hours with vectors. n = 2*10^5 is about 10 h for values on a
300 GFLOP/s machine (SKEW_SPECTRA.md §3). So the full spectrum past RAM is a workload of hours,
for n from the RAM limit up to about 10^5-2*10^5; beyond that only top-k, a window or the
density make sense at any speed.

## 3. Routes, and what each would take

**a. Top-k of a general matrix on the block product (recommended first; S-M).** A block Arnoldi
(or block Krylov-Schur for non-symmetric operators) on `matrix_block_multiply` with the same
block width rule (`matrix_block_width`: 4, 16 from 8 GB stored), the same start vectors, the same
checked pairs and the same memory plan as `block_krylov_schur`. The projected problem is a small
dense Hessenberg (block upper Hessenberg) solved by LAPACK `?hseqr` / `?trevc` in RAM. Expected:
passes divided by about the block width, so GENERAL_PASSES passes become roughly 15-25, at disk
speed (the symmetric rows above). It replaces Spectra's `GenEigsSolver` path in CpuIterative.cpp
(and with it the second Krylov implementation: one solver for every kind, the R2 rule). Group F
already names "block Arnoldi". Risk: non-normal matrices converge more slowly than symmetric ones
under block methods; the checked pairs and the "no convergence" error stay as they are.

**b. Many pairs (k in the hundreds to thousands) past RAM: Chebyshev-filtered subspace
iteration (M).** As SKEW_SPECTRA.md §3 decides for D, on symmetric stored matrices too: a block
of k + guard vectors, a polynomial filter applied by wide products (one pass per degree for the
whole block: the panel product of `A @ X` reads the matrix once for 2-64 columns, scorecard row
2), Rayleigh-Ritz in RAM. Its passes are degree x outer iterations, independent of k; Krylov's
grow with k. The basis (n x (k + guard)) is planned as the Krylov basis is (RAM, else a file).

**c. The full symmetric spectrum past RAM: a two-stage out-of-core reduction (L).** Stage 1
reduces the dense matrix to a band of width b (b = 64-256) by block Householder reflectors,
slab by slab: the same left-looking slab schedule as the slab LU and Cholesky
(`src/compute/ooc/SlabLu.cpp`, PR 390: slabs sized from the budget, the shared typed reader in,
the sink out), so it reads the trailing matrix about n / slab-width times and writes it once per
slab. Stage 2 (band to tridiagonal, n x b numbers: 0.5 GB at n = 2*10^5, b = 256) and the
tridiagonal solver (`?stedc` / `?stemr`: O(n^2), RAM) are in-RAM LAPACK. Values only stop there.
Vectors need the back-transform: Z (n x n, a file) multiplied by the stage-2 rotations (in RAM,
banded) and then by stage 1's reflectors (stored blocks, a file of the matrix's size), which is an
out-of-core panel product on the existing tiled GEMM (`ooc/TiledGemm.cpp`). Disk: the matrix,
the reflectors and Z, three files of 8 n^2 bytes. The general (non-symmetric) full spectrum has no
such route: the Hessenberg QR iteration needs the whole Hessenberg matrix in RAM, so `eig(A)` past
RAM keeps refusing. The full SVD past RAM is stage 1 as a two-sided band reduction (the same slab
code reading rows and columns) and in-RAM `?bdsdc`; it is the same build as the symmetric one.

**d. The spectral density, any n (S).** Stochastic Lanczos quadrature or the kernel polynomial
method (SKEW_SPECTRA.md §3): w probes x m steps, w = 8, m = 100 is about 100 passes of the
block product with 8 columns, i.e. about 100 reads of the file. Its counts are estimates with
error bars: they may warn, never decide a value (CLAUDE.md).

## 4. Recommendation

1. Build **a** (the general top-k on the block solver) first: it is the one route past RAM that
   is slow today by a factor of the block width or more, it deletes Spectra's general path, and it
   is small. Gate: the eigen atlas cells, `eigvals(A, k=4)` and `eig(A, k=4)` of this benchmark
   old vs new at 2x the free memory, and the in-RAM `eigvals_arnoldi` timing no worse.
2. Then **b** for symmetric stored matrices and D together (one driver), when a workload asks for
   hundreds of pairs past RAM.
3. **c** only when a workload asks for every eigenvalue of a matrix larger than RAM. It is the
   largest item (stage 1, the reflector store, the back-transform; about 1,000-1,500 lines),
   it should reuse the slab schedule rather than add a second, and it waits until that schedule
   ("Speed up linear algebra past RAM", 2026-12-22) has settled. Until then the refusal stays.
4. **d** with SKEW_SPECTRA's density work, one entry for every operator.

Not proposed: running LAPACK's in-RAM routines on a memory-mapped copy past RAM (they touch the
whole matrix O(n) times in no planned order: the slab schedule exists to avoid that), and any
silent switch from the full spectrum to top-k.
