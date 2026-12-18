# Algorithms

The algorithms behind the operations, as they run in R1 (CPU only; see
[[internals/Compute Architecture|Compute Architecture]] for the dispatch and the file map).

## Matrix multiplication

- **float32 / float64 / complex:** BLAS `?gemm` (OpenBLAS), called on the operands'
  storage, in RAM or a mapped file (out of core the OS pages: [[internals/Out of Core|Out of Core]]).
- **Integers:** exact through float64 `dgemm` when the measured operand bounds guarantee
  every partial sum is an integer below 2^53 (F-055); past that, each operand split into
  balanced base-2^w digits (|digit| <= 2^(w-1), k 2^(2w-2) < 2^53), one exact `dgemm` per
  digit pair, summed in 128 bits (`int_matmul_via_split_dgemm`: int64 n = 1537 52 s -> 0.27 s);
  the 128-bit loop when a partial sum leaves 128 bits or the buffers do not fit in RAM.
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
  the exact products, each column bit for bit the single one; m = max(64, 2k + 16) and max(2k + 1, 30),
  raised to 2k + 2 x the width. Its start block and the directions it adds after an invariant
  subspace come from SplitMix64 (the same vectors on every platform); Gram matrices and residual
  norms whose sums of squares would underflow or overflow are rescaled by a power of two.
  Everything else takes Spectra's implicitly restarted Arnoldi, m = max(2k + 1, 60) by default (a
  random n = 6000 matrix did not converge with 30), its vectors checked with fresh products too.
  Non-convergence raises (no partial answers); float32 input with `tol` below float32's epsilon
  raises up front.
  **The dense route** (LAPACK on the whole matrix, then the k largest) is taken where the Krylov
  parameters cannot be met, where the block basis would reach n, and where it is measured faster:
  a fixed rule for n <= 8192 (so the route does not depend on the machine), k >= max(20, n / 90)
  for a stored matrix and k >= n^2 / 12,500 for a causal closure (an iterative solve pays per
  expansion for its projected problem and residuals). There `eigvalsh(a, k)` and `eigh(a, k)` agree
  to rounding (LAPACK's values-only mode), on the iterative routes bit for bit.
- **Skew matrices:** `eigvals_skew` / `eig_skew` are dense: one Hermitian solve of -iA in
  complex128 (`skew_hermitian_solve`, O(n^3) time and 16 n^2 bytes, whatever k), giving exact
  +- pairs of purely imaginary values.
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
(`triangular_inverse` in CpuLinalg.cpp). `solve` with a triangular or diagonal `A` is one
triangular solve, no LU. `solve_triangular` checks that `A` is triangular, diagonal or identity
by class and then runs `solve`.

## Structure-aware shortcuts

Structure is the class, so a shortcut can never disagree with the values: identity and
diagonal matmul / inverse / determinant are O(N) or O(1), a triangular determinant is the
product of its diagonal, `eigvals` of a triangular or diagonal matrix is its diagonal. Each
operation's entry function lists its structure rules
([[project/protocols/Adding Operations|Adding Operations]] §3).

## Sprinkling

`pc.causet(n=..., spacetime=MinkowskiDiamond(d), seed=...)` (keyword arguments; `src/causet/Sprinkler.cpp`):

1. Points are drawn in blocks of 10,000; block `b` has its own generator seeded by a hash
   of `(seed, b)` (SplitMix64), so the points depend only on `(spacetime, n, seed)`.
   Each point is drawn uniformly in the diamond by rejection from its bounding box.
2. The points are sorted by time (stable), which labels the elements so that every
   relation lands in the upper triangle.
3. For every pair `i < j` the spacetime's causality test (Minkowski: `dt > 0` and
   `dt² > |dx|²`) gives bit `(i, j)` of a `TriangularMatrix<bool>`. The bulk form
   `CausalSpacetime::causal_row` writes a whole packed row; the Minkowski one
   (`src/causet/Spacetime.cpp`) reads the sorted points coordinate-major, tests 64 pairs a
   word in loops the compiler vectorises (an AVX2 build chosen at run time), and packs the
   results eight bytes per multiply. It does each pair's arithmetic exactly as `causality()`
   does (`-ffp-contract=off`), so the bits are the same.
4. Rows run on the thread pool in rounds of max(256, 2^25 / n) rows (about 2^24 pairs),
   visited `0, n-1, 1, n-2, ...` so every chunk has about the same work (row `i` has
   `n - i - 1` pairs). The sprinkle runs without the GIL; from n = 512 (n^2 >= 2^18) it is a
   watched call: it runs on a worker thread while the Python thread polls Ctrl-C and draws the
   progress line, and the loops stop at their next piece ([[internals/Out of Core|Out of Core]],
   "Ctrl-C and progress"). A smaller sprinkle runs on the calling thread, which checks Python's
   signals between rounds.

Speed (4 cores, AVX2): about 1.5 billion pairs a second per core in 4D and 2.5 in 2D; a
20,000-point 4D sprinkle takes 0.05 s (it took 1.4 s with the serial pair loop).

The `CausalSet` keeps only the seed: `coordinates()` regenerates the points (all `n` of
them, then picks the requested indices). Sprinkling holds all `n·d` coordinates in RAM while
it runs.

## Chain ranks, layers and a longest chain

`CausalSet.layers()` and `longest_chain()` (`src/math/CausalMatrix.cpp`) need, for each element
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
to its end after Ctrl-C. Below n = 64, and where the dense scratch would pass 2 GiB, it solves
$X(\alpha I + C) = C$ column by column instead: back
substitution, $X_{ij} = (C_{ij} - \sum_{i<m<j} C_{im} X_{mj}) / \alpha$, the sum over the set bits
of row $i$ of $C$; columns in parallel, each with one column of workspace.

