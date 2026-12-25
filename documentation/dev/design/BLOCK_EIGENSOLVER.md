# Block eigensolver for symmetric and antisymmetric operators (R1, maintainer 2026-12-06)

Status: design, prototype measured and a first build (session 20, Linux cloud VM, 2026-12-06/07).
Scope and deadline: R1.md §8, 2026-12-06 evening (done by Thursday 2026-12-10 evening; not solid
by ~12-12: it does not ship). Its NumPy prototype was `benchmarks/block_krylov_prototype.py`, deleted
once the engine's solver replaced it (git keeps it).

## 1. Why

Out of core every matrix-vector product of `eigvals_arnoldi` is a pass over the causal matrix's
file: 14.6 s at n = 10^6 on the Windows machine (explicit reads), and the drive throttles after
~2 minutes of it. The top 10 eigenvalues of the Pauli-Jordan operator D = 0.5 (C - C^T) take 31
products, so 31 passes: 696-801 s at n = 10^6, 21 min at n = 1.4 million. Passes are the cost;
a block method multiplies b vectors per pass. Nothing else left in R1 cuts the long out-of-core
runs' time by this much.

## 2. Today's path (the map)

- Python `pc.eigvals_arnoldi(a, k, m=None, tol=1e-6)` (`_internal/api/eigen.py`, docstring) ->
  `_ops.eigvals_arnoldi` (`_internal/ops.py`: k / m integer checks, k <= n, m default
  max(2k + 1, 30)) -> binding `eigvals_arnoldi` (`bindings/bind_math.cpp`, GIL released) ->
  entry `pycauset::eigvals_arnoldi` (`math/Decompositions.cpp`: k, m, tol checks, real input
  only, `is_exactly_symmetric`: the class, else every element) -> `cpu::eigvals_arnoldi`
  (`compute/cpu/CpuIterative.cpp`).
- The device: the structure rule (triangular, diagonal, identity: the diagonal, exactly); a
  dense solver below Krylov sizes; else Spectra: `SymEigsSolver` (implicitly restarted Lanczos)
  for symmetric input, `GenEigsSolver` (implicitly restarted Arnoldi, complex values) otherwise.
  **The antisymmetric Pauli-Jordan operator went to the general Arnoldi** (complex arithmetic
  in the projection, real parts of the values rounding noise, the order inside a +-i mu pair
  decided by that noise).
- The products: `MatVecOperator` -> `matrix_vector_multiply` (math/MatVec.cpp, the
  matvec entry: every class) -> for a lazy closure k (C +- C^T) (`BitClosureMatrix`, structure
  SYMMETRIC / ANTISYMMETRIC) the device's closure branch: `bit_rows_pass<false, double, true,
  true>` from 32,768 columns (one pass over the bits gives C x and C^T x), `bit_gather` +
  `bit_scatter` below.
- `bit_rows_pass` (CpuSolverMatvec.cpp): up to 64 row ranges of equal bit counts (boundaries
  from the matrix, never the thread count), each read in storage order through a `RangeReader`
  (explicit reads on Windows, the mapping elsewhere), blocks of 128 rows, column tiles of 8,192;
  the gather into `up`, the scatter into a per-range buffer, the buffers added in range order.
- Convergence: Spectra's residual test, ||A x - theta x|| <= tol max(|theta|, eps^(2/3)), on
  its recurrence estimate. No independent check of the returned values.
- Tests: tests/engine/test_eigensolvers.py, test_closures.py, the regressions (zero matrix,
  triangular, argument checks), test_explicit_reads.py (the Pauli-Jordan product). No atlas
  cells (NumPy has no such function). Benchmark: benchmarks/arnoldi_subspace.py (the 31).

## 3. Measurements (prototype, 4D diamond sprinkles, tol 1e-6)

Passes to convergence (the "check" column of the prototype adds the independent check below:
one pass of up to 16 vectors). Today's engine on the same sizes: 31 products for k = 2-10
(m = 30), 75 for k = 20 (m = 41).

| k | b = 1 (single, prototype) | b = 4, m = 64 | b = 8, m = 64 | b = 8, m = 96 | b = 12, m = 96 | b = 16, m = 96 | subspace iteration (best) |
|---|---|---|---|---|---|---|---|
| 2 | 11-12 | 9 | 8 | 8 | 7 | 7 | 9 |
| 4 | 25-29 | 14-15 | 11-12 | 11-12 | 10-11 | 10 | 16-17 |
| 10 | 28-30 | 14-15 | 12-13 | 12-13 | 11 | 10-11 | 17-18 |
| 20 | 62-69 | 25-26 | 21-22 | 19 | 16-17 | 16 | 31-33 |

n = 2,000, 5,000, 10,000, 20,000 and 30,000 (ordering fraction 0.093-0.101): the counts move by
one pass at most across sizes. Every converged value agrees with SciPy's `svds` to 1e-13 of the
largest. Block subspace iteration needs 1.5-2x the passes of block Krylov and many more
products: rejected. The b = 1 column reproduces today's 31 within 3, so the prototype's counts
are trustworthy.

Totals with the check (b = 8, m = 64): **k = 10: 13 passes against 31 (2.4x fewer); k = 20: 23
against 75 (3.3x); k = 4: 13 against 31; k = 2: 9 against 11 (m = 10) or 31 (default m).** Beyond
b = 8 the gain is one or two passes for 1.5-2x the arithmetic and the buffers: b = 8.

## 4. Design

### 4.1 Which operators, detected how

`eigvals_arnoldi` sends exactly symmetric real input (the class, else every element; as today)
and exactly antisymmetric real input (the class: `AntiSymmetricMatrix`, a lazy C - C^T; else,
for a dense matrix or a window, every element) to the new solver; everything else keeps
Spectra's Arnoldi. No tolerance decides anything. Output dtypes unchanged: float64 for symmetric,
complex128 otherwise; antisymmetric values are now exactly `0 + i mu` (real parts 0, not noise),
and each pair comes `+i mu` first.

### 4.2 The solver: block Krylov-Schur with W = A V kept

A basis V (n x c, orthonormal) and **W = A V from real products**. H = V^T W, made exactly
symmetric or antisymmetric, is the projection. Ritz pairs from H: symmetric by LAPACK's
`?syevd`; antisymmetric through the Hermitian -iH by `?heevd` (eigenvalue mu, vector y:
H y = i mu y). A pair +-i mu is one item whose real plane (Re y, Im y) is an invariant subspace of
H, so everything n-long stays real.

- Expansion: the next block is the newest block's residual W_new - V H(:, new), orthogonalized
  against V twice, made orthonormal with a rank cut (an invariant subspace drops directions;
  none left: fixed-seed directions, since with W kept any orthonormal direction is a valid
  Rayleigh-Ritz direction).
- Restart (basis full): keep the leading items' real columns (about half the basis, never
  fewer than the wanted ones): V Y, W Y, H = Y^T H Y. **No product, no recurrence**: the kept
  part's residual (W - V H) Y is R Y[new, :], R the newest block's residual, so the next block is
  made from R (n x b; it was the n x p residual of all of it). After a probe, whose fresh
  directions took the place of a block's residual, the residual of all of it.
- Convergence: the wanted values' residuals within half the threshold (§4.4), every step from
  the residual block R = W[:, new] - V H(:, new) (n x b; the older columns' residuals are in the
  basis already, each block's residual having made the next block): W y - theta V y = R y[new]
  to the projected solve's rounding, and with R = F T (Householder) its norm is ||T y[new]||,
  b x b work an item. The n-row Ritz vectors X = V Y are made once, when these pass, for the
  independent check; a check that then fails is told apart by the basis's own residuals
  ||W y - theta V y|| (from W: real products): within the target, the products disagree (the
  error), past it the residual block missed a part and the solve goes on.
- Cost besides the passes: O(n c b) per pass for the orthogonalization, the residual block and
  H's new columns, in three fused passes over V and one product (each pass reads a row chunk of
  V once for Z -= V S and V^T Z), plus the projected solve (c^3, on the BLAS threads), taken
  after every c^3 / min(n^2, n c b) expansions where that is above one (a stored matrix's pass
  or the expansion's own basis work, the smaller). The independent check multiplies a pass of
  whole items at a time (16 columns), never holding the n x k products. Until
  2026-12-25 the residuals were made from X = V Y and A X = W Y every step (n c k: at k = 300,
  n = 10^5, 168 s of 234 s) and the projected solve ran in Eigen on one thread (23 s a step at
  c = 2016, k = 1000).
- Memory: V and W, 2 n m doubles: n = 10^6, m = 64: 1 GB (today: Spectra's m + 1 vectors, 0.25
  GB). Stated in the docstring. Where both do not fit, V stays in RAM and W is a file
  (the plan's choice: both are its declared temporaries, V swept every pass, W about twice): n = 10^6, k = 1000 (m = 2016) holds 16 GB of basis and 8 GB of Ritz
  vectors in RAM, not 32 + 16 GB.

Why W and not a three-term block Lanczos: residuals from real products (the recurrence's
estimates are what fails under loss of orthogonality), restarts that are plain algebra, no
special cases for deflation. The price is the second n x m array.

### 4.3 The block product, per class

`matrix_block_multiply(a, X, w, Y)` (math/MatVec.cpp, next to the matvec entry): Y = A X
for w float64 vectors, **column c bit for bit `matrix_vector_multiply(a, X[:, c])`** as float64.

- **The one new kernel: the closure k (C +- C^T) over causal bits**, when its single products
  take the row pass (the matvec entry's conditions for that path, and n >= 32,768): one
  `bit_rows_pass` for all w vectors (w of 4, 8, 16). `bit_rows_pass` is generalized, not copied:
  the outer machinery (range boundaries, reader, pieces, blocks, tiles, the ordered merge) is
  shared, and only the innermost row-tile loop (`bit_rows_tile<..., W>`) is a template on the
  width, picked once per call (CLAUDE.md's rule). Every up_i and y_j adds its terms in the same
  order as the single pass, so the values are the single pass's bit for bit (the single pass
  skips x_i = 0 and adds x_i * 0 for the clear bits of a dense word; the block loop adds x_i for
  set bits only; a sum starting at +0 is never -0, so adding a zero changes nothing).
- **Memory of the scatter**: the single pass keeps one buffer per range (64 x n doubles at most
  1 GiB); w-wide that is 64 w n. Two cuts, neither changing a value: a range's buffer starts at
  its first column (a triangle's rows start later and later: ~2/3 of the full size), and the
  ranges run in waves of consecutive ranges whose buffers fit a budget (at least one range per
  thread), each wave added into y in range order before the next. The budget is a quarter of
  the available memory, between 1 and 4 GiB (a wave's end leaves the disk idle: §6, Windows);
  n = 10^6, w = 8: ~2.7 GB, one wave on a machine with 11 GB available. `heavy_items` runs a wave of fewer than 32 ranges on the pool
  (ParallelFor runs fewer than 32 items inline).
- **Every other class: w single products** through the matvec entry, with the same w = 4. It
  was w = 1 (w single products cost w passes, and the block method needs more products in all:
  k = 10, 96 against 29), until catalog 641: a Krylov space from one start vector holds one
  direction of each eigenspace, so a repeated eigenvalue came back once (10, 10, -10 gave 10,
  -10, 7 on float32, on any window, on a small closure). A block of w finds up to w copies, so
  there is no width 1. It cost 1.3-1.6x on float32 (n = 2,000-5,000, k = 10), nothing on a
  float64 window, 1.4x on a small closure (milliseconds). (`matrix_block_width`.) float32
  storage (dense, triangle, symmetric, antisymmetric) now has its block product, in single
  precision (X rounded to float32, one ?sgemm a panel or the packed kernel in float32): past the
  memory 40 passes became 10 (3.3-4.3x, EIGEN_PAST_RAM.md); in RAM 5-7% (n = 2,000-5,000).

### 4.4 The independent residual check, and the threshold

After convergence the returned values' Ritz vectors (k real columns) are **multiplied afresh**
(up to 16 per pass where the block product takes one pass; one each elsewhere) and each value's
residual ||A x - theta x|| / ||x|| is compared with its threshold. A value that fails raises
RuntimeError naming it; nothing is returned (no fallback). In the loop the residuals must reach
half the threshold, so rounding between W y and A (V y) cannot fail a converged value.

Threshold: `max(tol * max(|theta|, eps^(2/3) |theta_1|), rho)` with `rho = 64 eps sqrt(n) |theta_1|`
(the floor relative to the scale since the fuzz run of §8: Spectra's absolute eps^(2/3) passed
every Ritz value of a matrix of norm 1e-16 or 1e-150 at once, wrong by up to 60%)
(theta_1 the largest value: ||A|| for a normal A). The first term is today's (Spectra's)
contract. rho is new: a fresh product's rounding is of order eps sqrt(d) ||A|| (d terms per
row), so a value near 0 (k above the rank: a sparse causal set, an odd n's zero) can never show
a residual below tol eps^(2/3) with a real product; Spectra passed those on its recurrence
estimate. For such a value the guarantee is absolute: |theta - lambda| <= rho (a normal A). The
docstring says so.

### 4.5 Defaults

- Block width: 4 (above; 8 until the Windows measurements of §6: out of core a 4-wide pass costs
  a single pass, an 8-wide one 1.4-1.5), never 1 (catalog 641).
- m: `m=None` now means "the engine's default for the solver it takes" (Python passes 0):
  max(2k + 1, 60) for Arnoldi, max(64, 2k + 4w) for the block solver (w = 4: k = 20 gives 64).
  A given m is used as given, raised to 2k + 2w (room for the wanted values plus a block).

### 4.6 Determinism, platforms

- Same values on any thread count: the block product's sums are fixed by the matrix; the n-long
  products of the basis go in row blocks fixed by n, each in Eigen on one thread
  (EIGEN_DONT_PARALLELIZE), their partial sums added in block order. The projected solves run
  in LAPACK on the BLAS budget, whose count never changes around a call (BlasTurn): the same
  bits on every run with one budget, and a budget of 1 against 2 or 4 differs in the last bit
  (8.5e-16 of the largest value, eigvals_skew of a 2D sprinkle, n = 20,000, k = 60), as every
  LAPACK routine of the engine does; the start vectors come from Spectra's
  `SimpleRandom` (the same stream on every platform; `std::normal_distribution` is not).
- Different CPUs may differ in the last bits (Eigen's SIMD width; FMA allowed, R1.md §8).
- Windows rules (CLAUDE.md): no `__int128`, no `small` / `near` / `far`; the new kernel's lambdas
  use no outer type aliases; the inner loop is a function template (no nested generic lambdas);
  the per-call buffers are allocated once per call (not per tile).
- The w-wide rows on wider lanes, chosen once per call (`pick_bit_rows_tile_wide`): GCC / Clang
  compile the same body for AVX2 (`target`), MSVC runs it over SSE2 or AVX lanes (`fused_lanes`,
  intrinsics). The same adds in the same order: bit for bit the baseline's values (the
  bit-identity tests run whichever the CPU takes). Measured in §6 (Windows).

## 5. Adversarial review

Five lenses, answered.

1. **"The block method needs more products: in RAM it is slower."** True for in-RAM operators
   whose product costs w passes (k = 10: 96 products against 29); hence w = 1 there and w = 8
   only for the one-pass closure kernel (later: w = 4 everywhere, since one vector misses the
   copies of a repeated eigenvalue, catalog 641). For the closure in RAM from 32,768 rows the question is
   whether an 8-wide pass costs less than 2.4 single passes: measured in §6.
2. **"Bit-identical is asserted, not shown."** The outer pass is the same code for both, the
   inner loop's order argument is in §4.3; the test multiplies 4D and 2D closures (float64 and
   int8, factors 0.5, -2, 3; both signs; n = 33,000 and 40,000) by 8 and 16 random vectors and
   compares every column with `D @ x[:, c]` bit for bit, and runs with 1 and 4 threads.
3. **"Memory: 1 GB of basis plus the scatter buffers takes page cache from the out-of-core
   pass."** The buffers are at most a quarter of the available memory (and 4 GiB): n = 10^6,
   w = 8, ~2.7 GB, so with the basis ~12% of 32 GB; the pass reads 62.5 GB, of which ~25 GB stays
   resident at best. Measured on Windows (§6): a 4-wide pass in one wave costs a single pass, an
   8-wide one 1.4: fewer, fatter waves outweigh the page cache they take.
4. **"A fresh-product check can fail converged values on rounding alone, and rho hides wrong
   values."** In-loop half threshold vs check full threshold covers the first; rho bounds the
   absolute error of values below rho / tol (n = 10^6: below 1.4e-5 ||A||), which no method can
   resolve better from products in double precision. A wrong value from a bookkeeping bug has a
   residual of order |theta|, far above both.
5. **"Antisymmetric detection by class could take a window that is not antisymmetric."** A
   window takes the element check, not the class. The class rule holds for every view: a factor
   or transposition of an antisymmetric matrix is antisymmetric; a non-finite factor gives
   non-finite products, which raise ("not finite").

Also considered and rejected: block subspace iteration (§3); the thin matmul for every class
(not R1: no measured need, and a dense out-of-core symmetric matrix is not an R1 workload); the
real skew-symmetric Golub-Kahan form (the Hermitian -iH projection is the same Krylov space and
needs no new code); locking converged vectors (k <= 20 converge together in these spectra).

## 6. Feasibility measurements (Linux VM, 4 vCPUs, 15 GB RAM; 4D diamond, top 10, tol 1e-6)

In RAM (ms per pass; the top-10 end to end):

| n | single pass | w = 4 pass | w = 8 pass | top-10, w = 8 | top-10, w = 4 | old: 31 single products |
|---|---|---|---|---|---|---|
| 40,000 | 41 ms | 1.16-1.38x single | ~2.2x single | 1.95 s, 13 passes | 1.78 s, 19 passes | 1.27-1.64 s |
| 100,000 | 278 ms | | | 9.74 s, 14 passes | 7.89 s, 18 passes | 8.5-8.6 s |

In RAM the block solver is not faster: an 8-wide pass costs 2.2 single passes here (the w-wide
scatter is arithmetic, not memory traffic, on 4 cores) and the Eigen work of the projections
(~0.1-0.2 s a pass at n = 100,000) is of the order of a pass. In RAM a pass is a fraction of a
second; the solver is for the file.

Out of core, n = 600,000 (a 22.5 GB causal matrix, 1.5x RAM; the VM's disk read at ~600 MB/s, 22.5 GB in 37 s):

| | seconds |
|---|---|
| sprinkle | 141 |
| single pass (`D @ v`) | 39.0, 35.9 |
| 4-wide pass | 38.0 |
| 8-wide pass | 52.9 |
| top 10, w = 8 | **689 s, 14 passes** |
| top 10, w = 4 | 801 s, 19 passes |
| top 10, Arnoldi (31 single products, estimated from the passes) | ~1,160 |

Both widths give the same five mu to the printed 6 decimals (47445.602652, 14798.801998, ...).

A 4-wide pass costs one single pass (the disk is the limit); an 8-wide one 1.4x on 4 cores (the
arithmetic becomes the limit). The Windows machine (20 threads, 3.4 GB/s explicit reads: 19-21
s a single pass at n = 10^6) has 5x the cores for 6x the bandwidth: which width wins there is
for the A/B run (`pc._native._set_eigen_block_width(4 | 8)`).

### Windows (i9-10850K, 10 cores / 20 threads, 32 GB, NVMe; MSVC 14.44; 2026-12-07)

In RAM, ms per pass (best of 3; bit-identical to w single products in every case):

| n | single | w = 4 | w = 8 | w = 16 | note |
|---|---|---|---|---|---|
| 200,000 | 353 | 653 (1.85x) | 1,228 (3.48x) | 2,606 (7.4x) | SSE2 baseline (MSVC) |
| 200,000 | 350 | 562 (1.60x) | 978 (2.79x) | 1,938 (5.5x) | AVX lanes |
| 200,000 | 343 | 532 (1.55x) | 917 (2.67x) | | AVX lanes, tiles of 2,048 values |

The w-wide rows cost 2 w loads, 2 w adds and w stores per set bit: linear in w, so wider
lanes and L1-sized tiles help, nothing else does without changing the summation order. Top 10
in RAM (n = 200,000, AVX): width 4 12.5 s, width 8 15.0 s, width 1 15.3 s.

Out of core, n = 10^6 (62.5 GB of bits, explicit reads; sprinkle 209-221 s):

| | 1 GiB of scatter buffers (waves) | budget 1-4 GiB (one wave) |
|---|---|---|
| single pass | 18.2-19.3 s | (unchanged) |
| 4-wide pass | 21.2-21.9 s (2 waves) | 18.9-19.2 s |
| 8-wide pass | 32.9-34.3 s (3 waves) | 26.3-27.4 s |
| top 10, width 4 | 411.7 s (17 passes + a 16-wide check) | 380.1 s, again 388.3 s with temperatures logged (the same passes, every one 19 s, the drive at up to 78 C; 458.9 s in a run where two passes took 58-59 s, not explained); **343.9 s** with SplitMix64 start vectors (15 passes + the check: the old generator's start block had 3 directions, catalog 250), the same mu |
| top 10, width 8 | 495.6 s (13 passes + a 16-wide check) | ~430 s (13 x 28 s + the check; not run) |
| top 10, Spectra's Arnoldi (31 products, 2026-12-06) | 623 s | |

Both widths give the same values (mu 79088.628403, 24655.331412, 24643.041548, ...). A wave ends
with the disk idle while its last ranges compute; one wave makes a 4-wide pass cost a single
pass (the disk is the limit) and an 8-wide one 1.4 (the arithmetic is). Every `D @ v`-style pass
showed one progress bar per wave.

## 7. Go / no-go

**Go, built (2026-12-07); block width 4 since the Windows measurements.** Out of core, where the
solver matters: on the Windows machine (10 cores, NVMe at ~3.4 GB/s) a 4-wide pass costs a
single pass and an 8-wide one 1.5 (in one wave, AVX lanes), so the top 10 at n = 10^6 take
**380 s with width 4** (17 passes + the check) against ~430 s with width 8 (13 + the check) and
623 s for Spectra's 31 products (1.64x). On the 4-core Linux VM width 8 won (689 s against 801 s
at n = 600,000), measured before the AVX lanes and the one-wave budget; a faster disk or more
cores favour 4, a slower disk 8. One width for every machine: the values depend on it (to
rounding) and must not depend on the machine; 4 is also faster in RAM (n = 200,000: 12.5 s
against 15.0 s for 8 and 15.3 s single) and takes half the scatter buffers. In RAM it is level
with Arnoldi or faster: accepted, as a pass there costs a fraction of a second.

## 8. Fuzz against NumPy (after the build)

`fuzz_block.py` (session scratchpad; random symmetric / antisymmetric matrices, n = 4-1,500,
k = 1-23, default or given m, RAM or file; shapes Gaussian, low rank, integer, scaled by
10^-150..10^150, a zero block, repeated and clustered eigenvalues), the returned magnitudes
against `eigvalsh`'s k largest. First run (150 seeds): 28 off, two causes.
- **The absolute floor** (fixed): matrices of norm 1e-16 (the antisymmetric part of a symmetric
  matrix: rounding noise) to 1e-150 returned Ritz values wrong by up to 60%.
- **Multiplicity** (documented, not a defect of this solver): with one vector a pass (every
  class but the closures) an eigenvalue of multiplicity m > 1 comes back once (5, 5, 5, 2:
  k = 2 gives 5, 2), as from any single-vector Krylov method (Spectra's Lanczos too); a
  cluster within 1e-7 the same. The 8-wide passes see up to 8 copies.
