# Algorithms

Box in the engine map: [[internals/engine-map/Linear algebra|Linear algebra]] ([[internals/Architecture|Architecture]], section 5.3).

The algorithms behind the operations, as they run (CPU only; see
[[internals/Compute Architecture|Compute Architecture]] for the dispatch and the file map).

## Matrix multiplication

- **float32 / float64 / complex:** BLAS `?gemm` (OpenBLAS), called on the operands'
  storage, in RAM or a mapped file (out of core the OS pages: [[internals/Out of Core|Out of Core]]).
- **Integers:** exact through float64 `dgemm` when the measured operand bounds guarantee
  every partial sum is an integer below 2^53 (F-055); past that, each operand split into
  balanced base-2^w digits (|digit| <= 2^(w-1), k 2^(2w-2) < 2^53), one exact `dgemm` per
  digit pair, summed in 128 bits (`int_matmul_via_split_dgemm`: int64 n = 1537 52 s -> 0.27 s);
  the 128-bit loop when a partial sum leaves 128 bits (the split makes no RAM check: its buffers
  are storage).
  Overflow of the result dtype raises.
- **Bit matrices** (`bool`): a causal product `C @ C` (strict triangles) adds, for each set bit
  of row i of the left operand, the right operand's bit row into row i of the result
  (`cpu.matmul.bit_triangular`). A dense bit product is a popcount of `row_i AND column_j` over
  64-bit words per entry. Every bit count in the engine goes through one set of span helpers
  (`src/compute/cpu/Popcount.hpp`: AVX-512 `VPOPCNTDQ`, else the `POPCNT` instruction, else a
  portable copy, picked once per process; single words inline without a library call), so no
  kernel calls libgcc's software popcount (`tools/check_isa.py`, run in CI, reads the built
  module for it and for the dispatched kernel copies). Each
  dot product reads only the overlap of the two rows' set-word ranges (a causal triangle's
  rows and columns are empty on one side of the diagonal), and `M @ M.T` / `M.T @ M` of one
  stored bit matrix compute the symmetric half over one set of packed rows. The result counts
  paths: int32 for dense bit operands, int8 / int16 / int32 by n for `C @ C` (a count is at
  most n - 2; DType System §5.1).
- **Bit matrix times a vector:** every output is the exact sum of the selected values, rounded
  once to the result dtype (`order/families/Products.cpp`; `math/ExactSum.hpp`). Each vector is lifted onto
  int64 digit lanes: the fewest digits (at most 3) of `62 - bit_width(n)` bits that hold every
  value exactly, so n digit adds never overflow and integer adds in any order give the same sums.
  A float vector whose magnitudes span more than about 2^73 to 2^82 is cut below its third
  digit (deterministic, an absolute error below n times the last digit's unit). So the value
  never depends on the route, the thread count or the block width, and the routes are chosen
  for speed alone: from 32,768 columns (in parallel), one pass over the rows in storage order,
  tiled by columns, for either orientation (the row pass): a file-backed matrix is read once,
  through explicit reads out of core ([[internals/Out of Core|Out of Core]]). Below that, above
  ~5% set bits, byte tables (the "four Russians" method): `C @ x` looks up, per row byte, the
  sum of x over that byte's set bits (a 256-entry table per 8 columns); `x @ C` adds x_i into
  the bucket of each row byte, per 64-column chunk, then each bucket into its columns. Sparser
  matrices take the row pass too; under 2^20 bits, one thread visits the set bits one by one.
  Integer vectors use the same lanes and raise when the result dtype cannot hold a sum; a bool
  vector counts with popcounts. The lazy closures `k (C +- C^T)` add both directions' digits
  from one pass, round once and then scale by k. The iterative eigensolver's own products take
  one digit a value instead (below).
- **Structured operands:** identity and diagonal products are O(N²) scalings; triangular
  products skip the zero triangle and keep the class when the result has it (float and complex
  triangles: `?gemm` by block rows of the product, `A[I, Ib:] @ B[Ib:, Ib:]` with the operands
  unpacked dense, about a third of a full product's flops; real triangles below n = 128 a row
  loop). Other packed
  operands (the symmetric family, a transposed triangle) go to `?gemm` dense: each is written
  out from its stored rows, the mirrored half in 32 x 32 tiles through a small buffer (one
  thread below 2 MiB), and a factor or conjugation stays on the dense operand for BLAS to
  apply. The result's storage is not zeroed first (`?gemm` with beta = 0 writes all of it).

## Eigenvalues

- **Dense:** by function, not by the operand's class: `eigh` / `eigvalsh` call LAPACK `?syevd` /
  `?heevd`, `eig` / `eigvals` call `?geev` (also for a `SymmetricMatrix` or `HermitianMatrix`:
  the result is complex, as NumPy's), in the operand's precision. `eigvals` of a triangular,
  diagonal or identity matrix is its diagonal.
- **Top-k: `eigh` / `eig` / `eigvalsh` / `eigvals` with `k`, and `eigvals_arnoldi(a, k, m, tol)`:**
  one engine path, `cpu::eig_topk` (CpuIterative.cpp): the top-k eigenvalues by magnitude,
  and with them the unit eigenvectors, from products with vectors only, so `a` may be
  file-backed: the number of passes over it is the cost (one read of the file each). The Pauli-Jordan
  iD = i B (a closure, or a complex matrix whose values are all imaginary) is solved as B, the
  values times i. Symmetric and antisymmetric input (the class, else every element) take a
  block Krylov-Schur solver (`CpuBlockKrylov.cpp`, design in documentation/dev/design/BLOCK_EIGENSOLVER.md):
  it keeps the basis V and its products W = A V, takes Ritz pairs from the projection (for
  antisymmetric input from the Hermitian -iH, each pair kept as the real plane of its vector, so
  the values are exactly imaginary and come in exact pairs), restarts by plain algebra, and
  multiplies the returned values' Ritz vectors once more to check each residual (a failure
  raises); those checked vectors are the eigenvectors returned (`BlockVectors`: no extra pass).
  Values tied at the cut (a +- pair) are all returned, and the caller's order (ties positive
  first) picks which are kept. Its block width is 4 where one pass multiplies several vectors (the lazy closures
  `k (C +- C^T)` from 32,768 rows: `matrix_block_multiply`, one row pass for all), 1 elsewhere.
  Its products of a lazy closure, and the fresh check, round each vector value to one digit of
  its column before summing exactly (`BlockSums::OneDigit`: about 13 significant digits of the
  column's largest value at n = 10^5, 11 at 10^7; as fast as double sums, where exact sums made
  eigenvalue calls 1.5-1.7x slower; the top Pauli-Jordan eigenvalues agree with today's and with
  dense LAPACK to ~14 digits: PR 15). `pc._native._matrix_block_multiply(a, x, exact=True)` gives
  the exact products, each column bit for bit the single one; m = max(64, 2k + 16) (blocks of 4 on every
  operator: one vector finds one copy of a repeated eigenvalue), raised to 2k + 2 x the width. Its start block and the directions it adds after an invariant
  subspace come from SplitMix64 (the same vectors on every platform); Gram matrices and residual
  norms whose sums of squares would underflow or overflow are rescaled by a power of two.
  Everything else takes Spectra's implicitly restarted Arnoldi, m = max(4k + 20, 60) by default (a
  random n = 6000 matrix did not converge with 30 at k = 10; with 2k + 1 at k = 20-50 its restart
  count was a lottery in tol, 37-813 restarts, and its top-k set was wrong more often: 9 of 18
  cells against 2 of 18, benchmarks/eig_tolerance.py --general-m), every value checked with a fresh
  product of its Ritz vector too, the values-only calls included (a non-normal tridiagonal Toeplitz
  gave spurious values of modulus 28-30, norm 3.7, where only the vectors were checked).
  A general matrix the plan reads past the memory (`core::Plan::of` of the bytes its products
  read: a view's window, not its parent's file) takes the block solver instead, with a general projection
  (H's real Schur form gives real values and conjugate pairs a +- ib, a pair keeps the plane
  (Re y, Im y); m at least 4k + 20; the residual floor's scale also counts ||A q|| of the basis
  vectors): past the memory a pass is a read of the file, and it needs 7x fewer (k = 4 of a 7.2 GB
  file: 10 passes against 69). In memory Arnoldi stays, 3-12x faster on crowded spectra
  (EIGEN_PAST_RAM.md §3a); both return the top k to tol. Arnoldi returns one member of a
  conjugate pair cut by k, so its missing member is added before the order picks (+i first).
  Non-convergence raises (no partial answers); float32 input with `tol` below float32's epsilon
  raises up front.
  **The dense route** (LAPACK on the whole matrix, then the k largest) is taken where the Krylov
  parameters cannot be met, where the block basis would reach n, and where it is measured faster:
  a fixed rule for n <= 8192 (so the route does not depend on the machine), k >= max(20, n / 90)
  for a stored matrix and k >= n^2 / 12,500 for a causal closure (an iterative solve pays per
  expansion for its projected problem and residuals). There `eigvalsh(a, k)` and `eigh(a, k)` agree
  to rounding (LAPACK's values-only mode), on the iterative routes bit for bit.
- **Skew matrices:** `eigvals_skew` / `eig_skew` go through `eig_topk` and the block solver
  (`Decompositions.cpp`); a dense Hermitian solve of -iA in complex128 (`skew_hermitian_solve`,
  O(n^3) time and 16 n^2 bytes) where that route is dense, giving exact +- pairs of purely
  imaginary values.
- **Triangular, diagonal, identity:** `eigvals` returns the diagonal entries (exact, in their
  order; an inf or nan element still raises, as NumPy).

## Inverse and solves

`inv` is NumPy's algorithm: `solve(A, I)` by LU with partial pivoting (the recursive LU of `LuFactor.hpp`, `?getrf`'s result, and two
triangular solves, column-major on the row-major buffers; a large triangular solve is block
substitution along the triangle, a `?trsm` on each 512-wide diagonal block and `?gemm` updates
with Ctrl-C between them, `trsm_right` in CpuLinalg.cpp: panels of right-hand sides starved
OpenBLAS's right-sided `?trsm`, 3.2x NumPy at n = 9,000; see
[[internals/Compute Architecture|Compute Architecture]]). An
upper triangular matrix's inverse is upper triangular (the class is kept), a diagonal's is
elementwise, an identity's is `1/scale`: an upper triangular `A` (not transposed, no window) is
inverted by a blocked `?trtri` with `?trmm` panels and Ctrl-C between them
(`triangular_inverse` in CpuLinalg.cpp). The symmetric family keeps its class: a symmetric,
Hermitian or skew-Hermitian `A` (complex symmetric too) is inverted by LAPACK's Bunch-Kaufman
`?sytrf` / `?sytri` (`?hetrf` / `?hetri`; skew-Hermitian through the Hermitian iA), symmetric by
construction with a residual small on both sides (`symmetric_inverse` in CpuLinalg.cpp; keeping
one half of the LU inverse was kappa eps). An antisymmetric `A` takes the LU
inverse's antisymmetric part (no LAPACK routine), and an odd one raises "Singular matrix" (singular
by its class). An inf or nan element takes the LU solve in every class (NumPy's values).
`solve` with a triangular or diagonal `A` is one
triangular solve, no LU. With a thin right-hand side (up to 64 columns) a `TriangularMatrix` is
solved by substitution over its stored rows, read once (`solve_triangular_packed`, CpuMatvecPacked.cpp:
blocks of 256 rows, an upper triangle bottom-up, its transpose top-down); a wide one by `?trsm` on
the dense form. `solve_triangular` checks that `A` is triangular, diagonal or identity
by class and then runs `solve`.

## Structure-aware shortcuts

Structure is the class, so a shortcut can never disagree with the values: identity and
diagonal matmul / inverse / determinant are O(N) or O(1), a triangular determinant is the
product of its diagonal, `eigvals` of a triangular or diagonal matrix is its diagonal. Each
operation's entry function lists its structure rules
([[project/protocols/Adding Operations|Adding Operations]] §3).

## Sprinkling

`st.sprinkle(n, seed=...)` for a region `st` of `pycauset.spacetime` (`src/causet/Sprinkler.cpp`,
bound as `_sprinkle_points`):

1. The user's seed (an integer, or a string hashed to one) becomes the stream's 64-bit seed
   (`_stream_seed` in `causet.py`): the first 8 bytes, little-endian, of the SHA-256 of the
   text `pycauset sprinkle v{version}|{seed}|{n}|{class}|{args}`, with the sampler version
   (`_SAMPLER_VERSION` in `spacetime.py`), `n`, the space's class name and its constructor
   arguments as sorted JSON. So sprinkles of different sizes, or into different spaces, are
   independent: `sprinkle(1000, seed=1)` is not the first 1000 points of
   `sprinkle(4000, seed=1)`, and one seed serves every `n` of a finite-size scaling run.
   `density=` first draws `n` from a Poisson distribution with mean density times volume
   (NumPy's `default_rng(seed)`, from the user's seed).
2. Points are drawn in blocks of 10,000; block `b` has its own `std::mt19937_64` seeded by
   SplitMix64 of the stream's seed and `b` (`block_seed` in `Sprinkler.cpp`). Each point is
   drawn uniformly in the region by rejection from its bounding box, except
   `MinkowskiDiamond` from d = 7 (acceptance 1% there, 4e-9 at d = 20): there the slice's
   radius h = min(t, 1 - t) is drawn from its density h^(d-1) (h = u^(1/d) / 2, either side of
   t = 1/2), then a point of that (d-1)-ball (radius h v^(1/(d-1)), a Box-Muller direction),
   O(d) a point. A uniform is the top 53
   bits of one draw times 2^-53 (`uniform01` in `Spacetime.hpp`), not
   `std::uniform_real_distribution`, whose mapping is the standard library's own: the same
   `(space, n, seed)` gives the same points with every standard library and platform. The
   exceptions call the C library: the conformal spaces (`DeSitter`, `FLRW`), whose rejection
   test compares with `std::pow`, so a last-bit difference can move a point accepted within an
   ulp of the bound, and the direct diamond sampler (`pow`, `log`, `cos`), whose points can
   differ in their last bits. The volume is `log_volume()` in log space where it leaves the
   double range (past d ~ 400), and the density and a density sprinkle use it there.
3. The points are sorted by time (stable), which labels the elements so that every
   relation lands in the upper triangle.
4. The set stores the sorted points, coordinate-major, as embedded points
   (`order::EmbeddedPoints`); `c.C` is their relation matrix, whose bits are built from the
   points only when an operation needs them ([[internals/Order Layer|Order Layer]]). From
   2^18 points the call runs without the GIL as a watched call (`without_gil`:
   Ctrl-C and the progress line, [[internals/Out of Core|Out of Core]]).

`coordinates()` reads the stored points. Sprinkling holds all `n·d` coordinates in RAM.

Any change to the points a seed gives raises `_SAMPLER_VERSION` (version 1, to 2026-12: one
stream for every `n`, `std::uniform_real_distribution`; version 2: the above), and
`tests/engine/test_sampler.py` holds version 2's points. A saved sprinkle whose seed is kept
records the version in its metadata (`sampler`; absent means 1). Loading a file whose seed was
drawn by another version keeps its points but not its seed (`c.seed` is `None`), with a
`PyCausetStorageWarning`, since this version's `sprinkle(n, seed)` would give other points.

## Chain ranks, layers and a longest chain

`CausalSet.layers()` and `longest_chain()` (`src/math/CausalMatrix.cpp`, which hands a causal
matrix to `order::chain_ranks` in `src/order/families/Ranks.cpp`) need, for each element
j, the length of the longest chain ending at j. On a causal matrix (time-labelled, packed
triangle) the elements push in index order: blocks of 256 rows push within the block, then to
every later column, the columns split into ranges on the pool (each range's ranks written by
one task). Any other bool matrix (a user's order in another labelling) uses level sets on
dense bits: R_1 is every element and R_{k+1} the future of R_k (the OR of its rows), so j is in
R_k iff a chain of length k ends at j; a cycle never empties the set and raises. The chain is
read back from the ranks: the first element of the largest rank, then the first predecessor
one rank below.

## Derivation: Retarded Propagator ($K_R$)

We need to calculate the Retarded Propagator matrix $K_R$ for massive causal sets ($N \approx 10^6$). The generalized definition for a scalar field on a causal set is:

$$ K_R = \Phi(I - b\Phi)^{-1} $$

Where:
*   $\Phi = a C$
*   $C$: $N \times N$ Causal Matrix (Strictly Upper Triangular, Binary).
*   $I$: Identity Matrix.
*   $a, b$: Scalar constants derived from the spacetime dimension $d$, sprinkling density $\rho$, and field mass $m$.

### Derivation

Direct inversion of $(I - b\Phi)$ is $O(N^3)$ and produces a dense matrix. We can transform this into a form solvable by our existing efficient kernel.

Substitute $\Phi = aC$:
$$ K_R = aC(I - abC)^{-1} $$

Let $\alpha_{eff} = -\frac{1}{ab}$. Then:
$$ K_R = -\frac{1}{b} \left[ C (\alpha_{eff}I + C)^{-1} \right] $$

The term in the brackets, $X = C(\alpha_{eff}I + C)^{-1}$, is exactly the form solved by our existing `compute_k` kernel (which solves $X = C(a_{kernel}I+C)^{-1}$).

### How `compute_k` computes it

$C$ commutes with $\alpha I + C$, so $X = C(\alpha I + C)^{-1} = I - \alpha(\alpha I + C)^{-1}$:
the strict upper part of $X$ is $-\alpha$ times that of the inverse. `compute_k` writes
$\alpha I + C$ dense (from the bits), inverts it with LAPACK `?trtri` and stores $-\alpha$
times its strict upper triangle in a `TriangularMatrix` (`cpu::compute_k_matrix`; n = 2000
in ~35 ms). The `?trtri` is one unblocked call (n <= 16,384, the 2 GiB scratch bound), which runs
to its end after Ctrl-C. Below n = 64, and where the dense scratch would pass 2 GiB or half the free memory, it solves
$X(\alpha I + C) = C$ column by column instead: back
substitution, $X_{ij} = (C_{ij} - \sum_{i<m<j} C_{im} X_{mj}) / \alpha$, the sum over the set bits
of row $i$ of $C$; columns in parallel, each with one column of workspace.

