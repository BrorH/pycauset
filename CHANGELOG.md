# Changelog

All notable changes to PyCauset are documented in this file. The project follows
[Semantic Versioning](https://semver.org/).

## [Unreleased]

Built on the `r2` branch (Release 2).

### Added
- Files say more about where they come from (`pc.info`): `created` is local time with its UTC offset,
  and the writer record adds the machine's cores and RAM and the settings at the save (memory limit,
  lazy mode, threads); nothing names the person or the machine. A causal set drawn in the builder
  carries where (`c.drawn`: "Drawn with pc.build()" or "Drawn in the online causal set builder"),
  through saves, loads, copies and pickles; `c.drawn = None` removes it. `c.save` takes `attrs=`.
- `pc.kron` (NumPy's Kronecker product: one engine kernel over every dtype, structure and view,
  integers exact by their value bounds; `pc.outer` is now its case, a column times a row, and its
  own kernel is gone), `pc.inner`, `pc.tensordot` (vectors and matrices; results of at most two
  dimensions), `pc.multi_dot` (NumPy's cheapest order), `pc.diff` (window
  subtracts, `n`, `prepend`, `append`), and `pc.norm(x, ord, axis=, keepdims=)`: the vector norm of
  each row or column in one reduce-family pass (`AbsPower` accumulator), a pair of axes the matrix
  norm. The vector p-norms and the matrix 1 / inf norms now run on the same accumulator (their
  hand-written loops and the float64 copy of the operand they took are gone).
- Dense linear algebra past the memory: `lu_factor`, `solve`, `det`, `slogdet`, `lu`, `lu_solve`,
  `inv` and `cholesky` of a matrix whose factor is over a slab (1 GiB) run by column slabs of the
  factor (`src/compute/ooc/SlabLu.cpp`), with about 1.6 GB of RAM; the factor and the results are
  files when they do not fit. The slabs depend on the shape only, so the values are the same in RAM
  and in a file. At n = 40,000 (a 12.8 GB matrix) under a 4.3 GB memory limit: `solve` 229 s,
  `cholesky` 120 s, relative errors 1e-15 (they raised `MemoryError` before).
- Running sums and products: `pc.cumsum`, `pc.cumprod`, `pc.nancumsum`, `pc.nancumprod` and the
  methods `A.cumsum(axis)` / `A.cumprod(axis)` (so `np.cumsum(A)` stays in PyCauset), with `axis`
  (0, 1 or None: a vector in C order), `dtype=` (a safe cast) and `out=`. The first operation of the
  scan family (`src/math/ScanFamily.hpp`, design note `documentation/dev/design/SCAN_FAMILY.md`):
  one loop per axis for every step, every class and view read in stored order through the value
  reader, the result written through the families' sink (in RAM, on disk, explicit writes). NumPy's
  dtypes (int64 / uint64 for integers); integers exact (`OverflowError` where NumPy wraps); floats
  in NumPy's order, every prefix rounded to the result dtype; an upper triangle along its rows stays
  triangular.
- Shapes and construction (NumPy's names): `pc.reshape` / `A.reshape` (`-1` inferred), `pc.ravel` /
  `A.ravel()` (a vector is itself), `A.flatten()`, `A.item(...)`, and `float(A)` / `int(A)` /
  `complex(A)` of a one-element matrix or vector (copies through the row reader: every class,
  dtype and view, on disk when large); `pc.triu` / `pc.tril` (a square matrix with k = 0, or the
  strict k, gives a `TriangularMatrix`; other k a dense copy), `pc.tri`, `pc.eye` (k = 0 an
  `IdentityMatrix`), `pc.full`, `pc.arange` and `pc.linspace` (NumPy's dtypes and values), `pc.flip`
  / `pc.flipud` / `pc.fliplr` (copies), and `pc.concatenate` / `pc.hstack` / `pc.vstack` /
  `pc.block`, which return a `BlockMatrix` grid of the operands (O(1), no copy; `.copy()`
  assembles it; joined vectors give a new vector), with NumPy's shape checks and messages.
- `pc.nonzero(A)` / `A.nonzero()`, `pc.argwhere(A)`, `pc.flatnonzero(A)` and the one-argument
  `pc.where(c)` (= `nonzero(c)`; the three-argument form raises `NotImplementedError` for now):
  int64 PyCauset vectors (argwhere: an n x 2 int64 matrix), NumPy's row-major order, file-backed
  when large. One index tool (`index_positions`, math/Gather.hpp) reads any class and view: a
  causal or dense bool matrix in its own bits, other bool operands through `values::bit_words`,
  other dtypes as `!= 0` of their rows (no temporary mask). `A[mask]` and `A[mask] = x` take a
  mask of any class or view through it (a causal matrix, a transpose, a closure: no longer
  written out first), and so does a PyCauset bool vector as an index (it went through NumPy);
  `A[mask]` of a structured class reads each selected row once (no n^2 write-out).
- `pc.expm`, `pc.sqrtm`, `pc.logm`: the matrix exponential, principal square root and principal
  logarithm (SciPy's names and values: Pade scaling and squaring, the recursive Schur square root,
  inverse scaling and squaring; LAPACK `?gees` / `?trsyl3` from the engine's OpenBLAS). Every dtype,
  structure and view; a diagonal, identity, real symmetric, Hermitian or triangular matrix keeps its
  class, and e^C of a causal matrix is the finite series of C^k / k!. Differences from SciPy: `logm`
  of a singular matrix raises; `sqrtm` / `logm` of a matrix with inf or nan raise `ValueError`;
  `sqrtm`'s warning is `pc.PyCausetLinAlgWarning`.
- `M // N`, `M % N`, `divmod(M, N)`, `M << N`, `M >> N` and `M ** N` between two matrices or
  vectors (broadcast) and with a scalar on either side, and `pc.floor_divide`, `pc.remainder`
  (`pc.mod`), `pc.fmod`, `pc.left_shift`, `pc.right_shift`, `pc.power`, `pc.divmod` (and the NumPy
  ufuncs): NumPy's values (an integer divided by zero is 0, a shift past the bits is 0 or -1),
  exact integers (`INT_MIN // -1` and `int8 << 4` widen instead of wrapping), triangles and
  diagonals kept where zeros are.
- `pc.signbit`, `pc.isposinf`, `pc.isneginf`, `pc.isreal`, `pc.iscomplex`, `pc.logical_not` (and
  `np.signbit`, `np.logical_not`): bool results in one pass, as `isnan`, `isinf` and `isfinite`
  now are (bit-packed rows written directly, no intermediate matrices).
- Reductions (R2 B6 / B7): `pc.prod` (exact integers, `OverflowError` past 64 bits: PyCauset
  never wraps), `pc.count_nonzero` (bits by popcount), `pc.std` / `pc.var` with `ddof` (NumPy's
  two passes; complex input gives a real result), `pc.ptp`, `pc.argmax` / `pc.argmin` (the first
  occurrence in C order, the first nan wins, complex in lexicographic order), `pc.nansum`,
  `pc.nanmax`, `pc.nanmin`, `pc.nanmean` (NumPy's all-nan warnings), and `pc.mean` as a
  function; methods `.prod`, `.std`, `.var`, `.argmax`, `.argmin`, `.ptp`, so `np.std(M)`,
  `np.argmax(M)` and the others reach the engine. Every reduction (with `max`, `min`, `any`,
  `all`) takes `axis=0 / 1` and `keepdims` (a 1 x n / n x 1 matrix), in NumPy's result dtypes,
  for every structure, view and dtype, causal matrices from their bits.
- `pc.causet("a < b, b < c, a < d")`: a causal set from a poset string, relations written by hand (the rules are in `pc.causet`'s Notes and the Causal Sets guide): `<`, `>` and `=`; `<=` and `>=` are read as strict, with a warning. The relations that follow are added, a cycle raises, and the names are kept as `c.labels` (string labels, also `pc.causet(C, labels=[...])`; saved and loaded).

### Changed
- Pickles (multiprocessing, joblib, `copy.deepcopy`) and files share one stored form
  (`_internal/stored.py`). **Pickles written by an earlier version no longer load**: they raise a
  `ValueError` that says to unpickle them with that version and `pc.save` them (files of both
  versions load). A lazy view over a causal matrix's bits (the Pauli-Jordan operator, `C + C.T`,
  `2.5 * C`) now saves as its bits and loads back as the same view (iΔ of 4,000 elements: 1 MB, not
  128 MB). The file format is revision 3 (one record for the view, at the top level as in
  sections), and only revision 3 is read: **files of earlier versions no longer load**; they are
  refused with a message saying to open them with that version and save them again.
- The complex dtypes take NumPy's names: `complex64` and `complex128` (they were
  `complex_float32` and `complex_float64`, with the NumPy names as aliases). The old names are gone,
  with no aliases, and files saved under them no longer load. Every dtype's name is now its NumPy
  dtype's, so the Python layer's name maps are gone. The file format is revision 4 (the
  dtype names are in every file).
- `import pycauset` gives NumPy's OpenBLAS the same `OPENBLAS_THREAD_TIMEOUT` when NumPy was imported
  first: the import order no longer matters (it slowed PyCauset's calls 1.5-4x after a NumPy call;
  `pycauset._numpy_imported_first` is gone).

### Fixed
- One rule for the dtype several operands have together (`promotion::common`: `where`, `clip`,
  `concatenate`, `block`, `multi_dot`), whatever their order: integers beside two or more float32
  operands give float64 and keep their digits (they were rounded in float32), float32 with int16 and
  uint16 stays float32, `concatenate(..., dtype="float64")` takes float32 operands, uneven rows of `block` keep
  their float64 blocks exact, and the dtype of `multi_dot` no longer depends on the shapes. A plain
  Python number is converted once, from its full value: `float_power(float32 M, 2.1)` is exact to
  double precision, `logical_and(M, 1e-8)` and `where(1e-9, x, y)` read the number as true, and
  `copysign(uint16 M, -1)` is float32, as NumPy's.
- An element-wise, map, scan or gather result past the memory that the backing directory's disk
  cannot hold is refused before its file, with the same message as the linear algebra entries
  (`abs(A @ B)`, `A + B`, `(A @ B)[idx]`, `cumsum`, `flip` on a small disk failed at the file's sizing,
  or after writing the product's file first).
- An identity matrix (no stored bytes) loaded from a file could not be
  pickled or deep-copied ("storage holds 676 bytes, 0 expected").
- `pc.ldexp(x, 3)` and `np.ldexp(M, 3)` with a Python int exponent were refused (the int read as the matrix's
  float); it is an integer there, as NumPy's loop.
- out= and in place gave wrong values or changed an operand: `M ^= True` on a bool matrix, `logical_and/or/xor` with out=,
  `np.not_equal(X, C, out=C)` with a float triangle X, a refused `x -= D` that still wrote into the scaled view x,
  and an operand's cast taking the out= (`subtract(S, np.uint64(3), out=)`). An operand's preparation (its cast,
  its truth values) never takes the call's destination now (`convert_operand`), and a packed bool result is
  written word for word only from bit operands in its own layout.
- `np.array_equal(A, A)` and `np.array_equiv(A, A)` returned False whenever the NumPy export was refused (past
  the free RAM, or `set_export_max_bytes`): NumPy turns the error into False. PyCauset answers those two
  itself (`__array_function__`); every other NumPy function is unchanged.
- The signed minimum divided by -1: `remainder`, `fmod`, `%` and `divmod` of int32 / int64 killed
  the process (SIGFPE, the hardware division traps); they give NumPy's 0 (floor division: `-x`, or
  OverflowError past int64).
- In place and `out=` where the destination is also an operand: bool `&=`, `|=`, `^=`, `*=` with a
  transposed or structured (causal) operand wrote a packed word before reading all of it (all False,
  or the destination unchanged); such a bool result now goes to new storage, which the destination
  takes (word-for-word routes such as `C |= D` still write in place). `A -= B` with `B` uint64 and `A`
  an int64 triangle wrote B's widened copy into A and raised an internal error: operand copies
  (`widen`) never take a destination. A strict triangle `S += T` (a result with a diagonal) raises the
  no-casting `TypeError`, not a `ValueError` from the diagonal write.
- A scalar product of a scaled complex view folds the new factor into the view's only where that
  is exact (#100): `(M * 2) * 0.5` of a complex `M` holding `-inf + 0j` is `nan + nan j` as in
  NumPy (it read `-inf + 0j`), and `(M * 1j) * inf` of finite values is no longer `nan + nan j`
  everywhere.

## [0.8.0] - Release 1

Release 1. Versions 0.7.0 and 0.7.1 were tagged on 2026-09-03 without release notes and never
reached PyPI; the changes since 0.6.1 are listed here together.

Pre-alpha: these changes are breaking and come without compatibility shims.

### Added
- `pycauset.max` and `pycauset.min` are in `pycauset.__all__` (as `sum`).
- `pc.eigh(M, k=10)` (and `pc.eig`, `pc.eigvalsh`, `pc.eigvals` with `k`): the k eigenpairs of
  largest magnitude through matrix-vector products only, so the matrix can be larger than RAM
  (the Pauli-Jordan iD over a causal matrix in a file). Without `k`, every eigenpair as before.
- `pc.pauli_jordan(C, d=..., density=...)` and `CausalSet.pauli_jordan()`: the Pauli-Jordan
  matrix iD, a lazy complex128 view over the bits of C (2D) or of the links (4D); the
  eigensolvers take it as it is, with `k` out of core.
- `pc.array`: a vector for 1-D input, a matrix for 2-D (NumPy's constructor name).
  `pc.causet(100)` sprinkles like `pc.CausalSet(100)`.
- `pc.plot(c)`: a causal set's Hasse diagram. A set built from a causal matrix (no coordinates)
  is drawn in layers. The plots are top-level functions (`pc.plot`, `pc.plot_hasse`,
  `pc.plot_embedding`, `pc.plot_causal_matrix`, `pc.show`).
- `pc.causet(C)`: a causal set from a causal matrix or a 2-D array of 0 / 1 (as `matrix=`). PyCauset uses the
  strict relation (x < y): set diagonal entries (x <= x) are dropped with a warning; an order
  that is not naturally labelled (a relation below the diagonal) raises `ValueError`.
- plotly is a dependency (it was the `plot` extra).
- `pc.set_memory_pool` / `pc.get_memory_pool` (freed result storage kept for reuse) and
  `pc.set_io_trace` (the trace `pc.last_io_trace` reads; off by default).
- Booleans print as 1 / 0 (`print(c.C)`), a deliberate difference from NumPy;
  `pc.set_bool_print("blocks")` prints them as a grid of block characters (a heatmap in the
  terminal), `pc.get_bool_print()` reads the setting.
- Long calls stop on Ctrl-C (`KeyboardInterrupt`; only sprinkling did before), and calls running
  longer than 5 seconds show their progress and the time left on stderr (`pc.set_progress`).
- `pc.set_memory_reserve` / `pc.get_memory_reserve`: RAM PyCauset leaves free for the rest of the
  machine (10% of RAM, at most 2 GiB). Writing a result larger than RAM no longer freezes the
  machine: its pages go to disk as they are written, and kernels pause when free memory falls to
  the reserve.
- `pc.max`, `pc.min` and the methods `A.max()`, `A.min()` (NumPy's, exact for every dtype), and
  `A.value_bounds`: the exact `(lo, hi)` of an object's elements, kept until it changes and
  saved with it (the first part of value-bounds dtype selection).
- Computed values are remembered with the matrix until it changes: `determinant`, `slogdet`,
  `trace`, `sum`, `norm` (matrix norms), `matrix_rank`, `eigvals`, `eigvalsh`. A second call
  on the same matrix (and view) returns at once; any write discards them first. `pc.save`
  stores the scalar ones in the file and `pc.load` brings them back.

### Changed
- `pc.matrix` takes 2-D input only: a 1-D list or array raises `TypeError` (it returned a
  vector; use `pc.vector` or `pc.array`).
- `bool` `+`, `-` and `@` count without a warning (the dtype warning on bit operands is gone).
- float16 and complex32 mixed with a wider float follow NumPy and give the wider type (`float16 M
  + np.float32(1)` is float32). float32 with float64 stays float32, with its warning.
- `pc.svd`, `pc.svdvals`, `pc.matrix_rank`, `pc.pinv` and `pc.norm(M, 2)` of a matrix with an
  infinite element raise `LinAlgError`, as NumPy 2.5 does.
- `HermitianMatrix.astype(...)` to another complex dtype and `.copy()` of a view keep the packed
  Hermitian class.
- Windows: the long scans of large files (matrix-vector products over causal bits, row and
  column sums, relation counts, chains, layers) read the file with direct reads, ~20 in flight,
  instead of through its memory mapping (a pass over a 62.5 GB file 27 -> 15 s on an NVMe
  drive). Linux keeps the mapping.
- An exact integer matrix product whose values pass one float64 product's exact range (k x
  max|a| x max|b| from 2^53) runs as a few exact float64 products: int64 at n = 1537 takes
  0.27 s (52 s; NumPy 3.4 s).
- A vector slice and a matrix's row or column slice (`v[1:]`, `A[0, ::-1]`, `A[:, 2]`) are one
  strided copy: `v[1:]` of 3e7 float64 takes 23 ms (0.34 s).
- A diagonal matrix (or an identity of any shape) times any other class scales its rows or
  columns: `D @ A` at n = 4000 takes 27 ms (0.47 s: D was written out dense for a GEMM).
- A bool matrix or vector (a causal matrix, a CausalSet) pickles as packed bits: 8x smaller
  (twice the saved file for a triangle). Pickling is documented in Storage and Memory.
- `svdvals`, `eigvalsh`, `pinv`, `cond`, `matrix_rank` and `norm(M, 2 / -2 / 'nuc')` of a
  `DiagonalMatrix` or `IdentityMatrix` read its diagonal (n = 2049: under 1 ms, 0.8-3.1 s before);
  `pinv` of one is a `DiagonalMatrix`. `norm(M, 1 / -1 / inf / -inf)` reads the matrix once, in
  parallel (2-10x faster, the same values).
- A complex structured matrix keeps its class under a scalar that narrows it to complex64
  (`np.float32(2) * D` of a complex128 `DiagonalMatrix`, `(2 * T) * np.float32(3)`), and a
  complex `DiagonalMatrix` / `IdentityMatrix` divided by a scalar stays diagonal (both were
  `DenseMatrix`); a `HermitianMatrix` / `SkewHermitianMatrix` divided by a real scalar keeps its kind.
- `bool + bool` and `bool - bool` (int8 counts) are 4x faster (n = 4000 on one thread: 17 -> 4 ms).
- The Windows binaries are under a fifth of their size (the core library and the extension, 65
  and 12 MB, are now one module of about 15 MB) and a clean build takes under half the time: a
  parallel loop's scheduler is compiled once, not once per kernel, and the engine is linked into
  the extension with nothing exported but its init function.
- Element access and iteration at NumPy's speed (no API change): `M[i, j]`, `M[i, j] = x`,
  `v[i]`, `v[i] = x`, `for x in v`, `list(v)` take 0.025-0.045 us for every class, dtype and
  view (0.22-0.43 us before; NumPy 0.02-0.05). A row, `M[i]` and `for row in M`, is read in
  bulk: dense 5.8 -> 0.75 us at n = 500, causal 8.0 -> 2.0 us (NumPy 0.06: a row is a new
  vector).
- Fancy indexing at NumPy's speed for selections of thousands of elements: `B[idx]`,
  `B[:, idx]`, `B[i, idx]`, paired arrays, `B[mask]` and their assignments of a dense matrix are
  one pass over the storage (they went through an element read and write each). float64 at
  n = 200: `B[idx]` 145 -> 3 us, `B[B > 0]` 825 -> 69 us, `B[idx] = 1` 82 -> 2.4 us (NumPy 3,
  177, 3.7); at n = 2000 0.3-0.7x NumPy's time. A bool matrix used as a mask is read in place, no
  longer exported through Python (it was refused past the export ceiling). Behaviour changes: a
  uint64 index of 2^63 or more raises `IndexError` (it wrapped negative and counted from the
  end), also in a non-native byte order; a symmetric-family `S[:, idx]` reads rows in tiles (n =
  200 53 -> 26 us; NumPy 5).
- Complex `A / k` for `k` a power of two is computed as NumPy divides (Smith's method) instead
  of being the view `A * (1/k)`, whose zero signs differ: `(-0 + 0j) / 2` is `0j`, as in NumPy.
  Real dtypes keep the O(1) view.
- The element-wise product of two `SkewHermitianMatrix` is a `HermitianMatrix`, and of a
  `HermitianMatrix` and a `SkewHermitianMatrix` a `SkewHermitianMatrix` (both were
  `DenseMatrix`; same values, computed over the stored triangle: complex64 n = 1024 3.1 ->
  ~1.1 ms).
- `eigvals_arnoldi` of a symmetric or antisymmetric matrix takes a block Krylov-Schur solver
  (Arnoldi stays for the rest). The lazy closures `k * (C - C.T)` and `k * (C + C.T)` of a causal
  matrix of 32,768 elements or more multiply 4 vectors in one pass over C's bits, each product
  bit for bit the single one, so the 10 largest eigenvalues of a 4D Pauli-Jordan matrix of
  10^6 elements take 15 passes over the file and a final check instead of 31 passes.
  Antisymmetric values are exactly imaginary and come in exact pairs, +i mu first. Every returned value of these solvers is checked with a fresh
  product, and a value that fails raises RuntimeError. A value near 0 (k above the rank) is
  accepted at the rounding level of a product, `64 eps sqrt(n) |w_1|`: those failed to converge
  or passed on an estimate before. `m=None` is the default for the solver taken (max(64, 2k + 16)
  for the 4-vector passes); the solver keeps the vectors and their products, 2 n m doubles.
- `eigvals_arnoldi(a, k, m=None, tol=1e-6)`: the subspace size `m` is optional; for one product
  per pass the default is max(2k + 1, 30) (the 4-vector passes and Arnoldi have their own, in
  the docstring), chosen by counting matrix-vector products (each one a pass over the file out
  of core) on Pauli-Jordan matrices of 4D causal sets: the top 10 at n = 400,000 take 31
  products where m = 21 took 36; k = 4 takes 31 where m = 9 took 324.
- Faster small operations and views over causal bits (no API change): the engine's worker
  threads look for new work for 0.2 ms before sleeping, so back-to-back parallel loops (an
  iterative solver's products, element-wise steps at n = 1024) no longer wait ~30 us to wake
  them (20-40% faster there); `max` / `min` of `C + C.T`, `C - C.T` and `k * C` stop at the
  first set and clear bit (like NumPy's bool reductions; 0.18x -> 1.2x NumPy), `diagonal` of
  them reads C's bits directly; unit vectors under `+ - * /` and scalar ops keep their
  shortcut when transposed, and two unit vectors compare without being written out (0.35x ->
  20-70x NumPy at 2^20). `diagonal(A, k)` of views (a factor, `conj`, `.T`) and of packed
  matrices off the main diagonal reads the stored values in one pass and applies the view
  once over them (complex views 0.2x -> 0.6-1x NumPy; the median diagonal cell 0.5x -> 1.05x).
  Products with symmetric-family or triangular operands write them out dense in one tiled
  pass and leave their factor and conjugation to BLAS, and no product result is zeroed before
  BLAS overwrites it (the median matmul cell at n = 384 0.87x -> 1.01x NumPy); the dot of two
  integer unit vectors no longer writes them out (1.8 ms -> 3 us at 2^20). A product of two
  float or complex triangles runs `?gemm` over each block row of the product (about a third of
  a full product's flops) instead of `?trmm` or, for complex, a full product packed afterwards
  (float32 n = 2000 30.7 -> 20.6 ms, NumPy's dense product 31.5; complex64 n = 384 1.69 ->
  1.07 ms, NumPy 1.08). `+ - *` of symmetric, antisymmetric and (skew-)Hermitian matrices under
  views (a factor, `conj`, `.T`), of mixed kinds too, run over the stored triangle (complex64
  `2.5 * K + 2.5 * K` at n = 1024 3.5 -> ~0.8 ms), and a symmetric or antisymmetric matrix
  under a factor compared with a scalar reads its stored rows (float32 `2.5 * S >= k`
  0.75 -> 0.22 ms). `sum` and `norm` of a bool symmetric matrix count its stored bytes (n = 1024
  0.68 / 2.8 ms -> 0.05 ms). `C + C.T` closures are written out eight cells per multiply from
  C's bits (8x faster), and `&`, `|`, `^` of two of them and `~` of one the same way (n = 1024
  0.29 -> 0.12 ms, NumPy's bool `&` 0.11). A complex symmetric, antisymmetric or (skew-)Hermitian
  matrix under a view (a factor, `conj`, `.T`) with a scalar reads its stored rows instead of a
  complex128 copy of the whole operand (complex64 `(2.5 * H) * 1j` at n = 1024 1.6 -> 1.0 ms).
  `A.T / B.T` of triangles is computed as `(A / B).T` (float32 n = 1024 1.35 -> 0.30 ms). Bool
  operands into float results run without a branch per element: `B * 2.5` at n = 1024 1.25 ->
  0.39 ms, `B / B` 3.0 -> 0.38 ms (NumPy 0.65 / 1.2). A matrix or vector under a factor compared
  with a scalar is read as stored and scaled in the loop (float32 `(2.5 * A) >= k` at n = 1024
  0.49 -> 0.19 ms; a triangle 0.53 -> 0.12 ms, its structure kept in one pass). Complex views
  are applied over whole spans with the factor classified once (complex64 `conj(A) + 1` at
  n = 1024 0.51 -> 0.31 ms); scalar ops of a real symmetric or antisymmetric matrix under a
  view run over its stored rows. Two antisymmetric matrices compare over the stored triangle
  (float32 `K == L` 1.5 -> 0.5 ms, float64 1.4 -> 0.5 ms), and `A.T op B.T` of two dense
  matrices compares as `(A op B).T`. A product of conjugated complex triangles passes the
  conjugation to BLAS instead of copying each operand first (complex64 `conj(T) @ conj(U)` at
  n = 384 2.4 -> 1.2 ms, NumPy 1.3). Complex division runs without a branch per element
  (complex64 `2 / v` of 2^20 random values on one thread 26 -> 8.4 ms, NumPy 7.6).
- Integer `+ - *` (between matrices or vectors, and with a scalar) and `-A` no longer wrap: when
  the result could leave NumPy's dtype (judged from the operands' exact value ranges), it gets
  the smallest wider integer dtype that holds it (`int8` 100 + 100 is `int16` 200; `uint8 - uint8`
  that can go negative is `int16`; `int8 A + 300` is `int16` where NumPy raises); past 64 bits
  `OverflowError`. Otherwise the dtype is NumPy's. Integer products (`@`, `matmul`, `dot`) widen
  the same way instead of raising `OverflowError` when an entry leaves NumPy's dtype. uint64 with a
  signed integer (which raised; NumPy gives an inexact float64) is computed exactly in int64 or
  uint64.
- `C @ C` of a causal matrix (path counts, at most n - 2) is `int8` for n <= 129 and `int16` up to
  n = 32,769 (it was `int32`): half the memory for typical causal sets.
- `pc.diagonal` and `pc.diag` follow NumPy: `pc.diagonal(A, offset=0)` (and `A.diagonal()`)
  returns the diagonal as a vector of A's dtype; `pc.diag(v)` builds a `DiagonalMatrix` from a
  1-D input and returns the diagonal of a 2-D one. `pc.diagonal(v)` used to build the
  matrix: write `pc.diag(v)`.
- `CausalSet.links()` returns the engine's bool `TriangularMatrix` (packed bits), not a dense
  NumPy array.
- Storage: an object is placed in RAM or a file once, when it is made; nothing is moved to
  disk later (the memory governor used to spill live objects, which could crash an operation
  under memory pressure). A temporary `.tmp` file is deleted when the last object using it
  goes, not at exit; temp names carry the process id, so several processes can share a
  backing directory; the RAM budget respects container / cgroup memory limits; file-backed
  objects hold no open file descriptor; `pc.save` really syncs the file (flushes failed
  silently before).
- Removed: `pc.keep_temp_files` (temp files go with their objects; use `pc.save` to keep
  one) and `matrix.get_accelerator()` (its handle could dangle; `matrix.hint(...)` stays).
- `HermitianMatrix * 1j` (any non-real factor) returns a dense matrix: the result is not
  Hermitian. `fill` and writes into scaled / conjugated / transposed views of every class
  give the written values; `from_triangular` reads its argument's view (and rejects a lower
  triangle); `random(..., p)` rejects p outside [0, 1]; writing 0 below a float triangle
  is accepted, as for the bit triangle.
- `m.size` and `v.size` are attributes (the element count), as NumPy's `ndarray.size`; they
  were methods.
- Dtype strings: NumPy's type codes mean what they mean in NumPy (`"i8"` is int64, `"u8"`
  uint64, `"f4"` float32); `"i8"` used to give int8. `np.longdouble` raises instead of
  narrowing to float64 silently.
- `pc.matrix` / `pc.vector` from lists containing NumPy scalars take NumPy's dtype
  (`[np.complex64(1j), 2]` lost its imaginary part); `pc.vector([])` is float64.
- Matrix with scalar follows the matrix rules, with the scalar as an operand of its dtype (a
  NumPy scalar its own; a Python scalar the matrix's): `float32 M + np.float64(1)` stays float32
  (warned; NumPy widens), `int8 M + np.uint64(1)` is exact in int64 (NumPy: float64), `int8 M / 1`
  is float64 as in NumPy. `np.float64` / `np.complex128` count as NumPy scalars.
- Fixed: element-wise ops of a structured matrix with a 1x1 operand (`Diagonal(3) +
  Diagonal(1)`) dropped broadcast values; `I @ X` rounded int64 / uint64 values above 2**53.
- `to_numpy(x, copy=False)` raises (every export is a copy); `np.asarray(block_matrix)` works;
  `to_numpy(..., dtype=...)` counts the converted array in the size guard. Linear algebra on a
  BlockMatrix raises `TypeError` (convert explicitly).
- `pc.save`: staging files are unique (two concurrent saves could swap payloads), the saved
  file is fsynced, and saved derived values are only brought back by the same build.
  `load_npy` memory-maps the file.
- `pc.TriangularMatrix(4.0)` and other float sizes raise (as NumPy); `debug_mode` no longer
  logs allocations.
- Faster on structured, transposed, windowed and bool matrices (no API change): whole-matrix
  reads go through a bulk reader of the packed storage, so structured `& | ^ ~ /`, scalar
  ops, sums and norms are 2-10x faster (most at or past NumPy); dot with a unit vector and
  symmetric matrix-vector products too. Integer unit-vector dots return an exact `int`.
- `-v`, `s * v` and `v.conj()` of float / complex vectors are views (no copy), as for
  matrices.
- Faster linear algebra (no API change): solve / invert / det 1.6-1.8x NumPy's speed,
  cholesky 2.4x, svd 1.3x (was 0.5-0.7x). `svd(compute_uv=False)` and `svdvals` compute
  only the values. `import pycauset` sets `OPENBLAS_THREAD_TIMEOUT=18` unless it is already set
  (OpenBLAS's threads wait about 0.1 ms for more work; Performance Guide).
- Indexing follows NumPy's shapes: `M[0, :]`, `M[:, 0]` and paired index arrays
  (`M[[0, 1], [2, 1]]`) return 1-D vectors (were 1 x n / n x 1 matrices).
- Requires Python 3.10+ and NumPy 2 (the code already needed 3.10; NumPy 2's promotion rules
  are the oracle every test checks against). Was declared as 3.8+ and NumPy 1.20+.
- Internal native helpers are no longer public names (`pc.sprinkle`, `pc.make_coordinates`,
  `pc.CausalSpacetime`, the native `pc.MinkowskiDiamond`, `pc.matrix_norm`,
  `pc.vector_norm`); use `pc.causet`, `pc.spacetime.MinkowskiDiamond`, `pc.norm`.
  `pc.seed` (read by nothing) is removed.
- The engine no longer prints to stdout / stderr (streamed matmuls and large file-backed
  allocations printed a line each).
- `spacetime.MinkowskiDiamond(d)` is the Minkowski causal diamond in every dimension: points
  are uniform in |x| < min(t, 1 - t) with coordinates (t, x), and the order is Minkowski
  causality (for d > 2 it was a coordinate-wise order on a cube). Coordinates are (t, x) in
  d = 2 too (were lightcone coordinates); `volume()` is the true volume (1/2 in d = 2).
- Fields and spacetimes other than the Minkowski diamond are moved out of the package (to
  `experimental/physics` in the repository) until a later release. Lightweight plots stay
  (`pc.plot_embedding`, `pc.plot_hasse`, `pc.plot_causal_matrix`, `pc.show`); the diamond
  declares its outline and axes.
- Element-wise `+ - *` of upper triangular matrices return a `TriangularMatrix` (with a
  diagonal exactly when the result can be non-zero there), also with a diagonal or identity
  operand; these were dense results before. Values and dtypes unchanged.
- `matrix (+ - * /) vector` broadcasts the vector as a row, as NumPy does with a 1-D operand
  (it raised `TypeError`). `ndarray @ matrix` works (1-D left operand: a 1-D result).
- Indexing: `m[...]`, Python lists (`m[[0, 2], :]`) and NumPy integer scalars index as in NumPy.
- `&`, `|`, `^`, `~` work for bool and integer matrices and vectors of every structure and
  view, with NumPy's dtype rules (`pc.bitwise_and` on integers is an integer operation; it
  used to cast to bool). Float/complex operands raise `TypeError`.
- `TriangularMatrix(n, dtype="bool", has_diagonal=True)`: bit triangles with a diagonal.
  `UnitVector(n, k, dtype=...)` for every dtype.
- `invert` / `inverse` run in the engine for every dtype, structure and view (NumPy's
  algorithm, no NumPy fallback); the inverse of an upper triangular matrix is a
  `TriangularMatrix`; singular input raises `LinAlgError`.
- `eig`, `eigvals`, `eigh`, `eigvalsh`, `cholesky`, `qr` and `pinv` run in the engine for
  every dtype, structure and view, in NumPy's LAPACK dtype (single precision for
  float16/float32/complex32/complex64 input); no NumPy fallback. `eig`/`eigvals` always return
  complex results (NumPy returns a real array when every eigenvalue happens to be real).
  `eigh`/`eigvalsh`/`cholesky` read the lower triangle, as NumPy; `eigvalsh` no longer
  consults the `is_hermitian` property. `cholesky` of a matrix that is not positive definite
  raises `LinAlgError`. `qr` supports `mode='reduced'|'complete'|'r'`; `'raw'` raises.
- `lu`, `outer`, `cross`, `vecdot`, `norm(x, ord)`, `matrix_rank` and `cond` run in the
  engine for every dtype (`lu` was float32/float64 only; the others were NumPy). `outer`
  takes vectors of any lengths and follows NumPy's multiply dtype (it used to require equal
  lengths); `cross` follows NumPy's dtype (it was float64) and rejects bool.
- Fixed: `matrix_rank` of a triangular (e.g. causal) matrix counted its non-zero diagonal;
  a strictly triangular matrix of ones now has rank n - 1, not 0.
- `obj.properties` is removed (the boolean structure flags `is_symmetric`,
  `is_upper_triangular`, `is_zero`, ..., their validation and propagation, and the
  `properties` entry of saved files). Structure is the class (`TriangularMatrix`,
  `SymmetricMatrix`, `HermitianMatrix`, `DiagonalMatrix`, ...).
- `pc.symmetric`, `pc.antisymmetric`, `pc.diagonal` return `SymmetricMatrix`,
  `AntiSymmetricMatrix`, `DiagonalMatrix` in the input's exact dtype (complex too); new
  `pc.hermitian`. `solve_triangular` takes a `TriangularMatrix` (or its transpose),
  `DiagonalMatrix` or `IdentityMatrix`.
- Writing to a loaded matrix no longer changes the saved file (copy-on-write mapping, as the
  container contract states); `pc.save` replaces files atomically.
- `M @ v` / `v @ M` are matmul with a 1-D operand: integer results that overflow their dtype
  raise `OverflowError`, as integer matmul does (they used to wrap).
- Fixed: scaled views of transposed non-square matrices (`B.T * 2`) and transposed windows
  (`A[1:4, 2:6].T`) returned wrong values; `I @ v` for a float identity returned the first
  element only.
- `np.asarray(M)` exports every class in its own dtype (structured classes used to export as
  float64).
- File-backed operands (or ones above the IO streaming threshold) no longer make `matmul`
  and `invert` run element by element in Python through NumPy (matmul returned float for
  every dtype on that path).
- New structure x dtype combinations: `DiagonalMatrix` and `IdentityMatrix` in float16,
  float32, complex_float32/64; `TriangularMatrix`, `SymmetricMatrix`, `AntiSymmetricMatrix` in
  complex_float32/64; every structured class also in complex_float16 (interleaved float16
  pairs). New classes `HermitianMatrix` (`A == A.conj().T`) and
  `SkewHermitianMatrix` (`A == -A.conj().T`) for complex dtypes; a complex `SymmetricMatrix`
  is `A == A.T`. A combination that does not exist raises `ValueError` saying why.
- Complex division follows NumPy's algorithm (division by a signed zero gives NumPy's
  infinities). `A.conjugate()` is an alias of `A.conj()`.
- The old result caches are removed (cached values went stale after `M[i, j] = v`, and
  `is_zero=True` made `det` 0): computed values are kept only as described under Added, and any
  write discards them. Save files no longer have a `cached` section or `.objects/` sidecar.
- `~A` follows NumPy for structured matrices (every element is complemented, so the result
  is dense). `AntiSymmetricMatrix` requires a signed dtype.
- `solve`, `solve_triangular`, `lstsq`, `pinv`, `svd`, `svdvals` and `slogdet` run in the
  engine for every dtype, structure and view (no NumPy fallback); `svd` returns NumPy's
  shapes, `full_matrices=True` by default.
- Matrix products keep structure where the product has it: upper triangular @ upper
  triangular is a `TriangularMatrix` and diagonal @ diagonal a `DiagonalMatrix` for every
  real dtype with that class (was float64/int32 only); complex products use BLAS.
- `A += B` / `A += s` mean `A = A + B` (one code path; the separate in-place bindings are
  removed). float16 / complex-float16 matrices support `+ s` and `- s` with any real scalar.
- One class per structure; the element type is `A.dtype`: `DenseMatrix`, `TriangularMatrix`
  (causal matrices are dtype `bool`), `DiagonalMatrix`, `IdentityMatrix`, `SymmetricMatrix`,
  `AntiSymmetricMatrix`, `DenseVector`, `UnitVector`. The per-dtype classes (`FloatMatrix`,
  `IntegerMatrix`, `TriangularBitMatrix`, `Int16Vector`, ...) are removed.
- `zeros`, `ones`, `empty` without `dtype` return float64 (as NumPy); the dtype-deferred
  wrapper is removed.
- `pycauset.matrix(n)` no longer switches to float32 for n >= 10,000; nested lists are always
  dense (no structure inferred from values).
- Saved files record `structure` and `dtype`.
- Lazy results: integer `k * A` / `-A` are O(1) views; `C + C.T` / `C - C.T` of a causal matrix
  are read from its bits. Floating-point results of combined lazy steps may differ from
  step-by-step evaluation in the last digits (deterministic). `A.is_lazy`, `pycauset.materialize`.

- Vector arithmetic follows the matrix (NumPy) dtype rules: `int8` vector `+ 1` stays `int8`
  (was float64); `v / 2`, `2 - v`, `-v`, `v * w`, `v / w` are supported; integer `dot`
  returns an exact `int`. `2 / A` works for matrices.
- Warnings are deduplicated by Python's warnings filter only (no hidden "warn once" state);
  the int32 accumulator notices are removed.

### Removed
- The complex32 dtype (`pycauset.complex_float16`, the `"complex16"` name): NumPy has no
  half-precision complex, no BLAS routine takes it and no hardware computes in it, so it only
  saved memory and the oracle could not check it. Files saved with it no longer load.
- `pycauset.MemoryHint`, `pycauset.AccessPattern` and `A.hint(...)`: three of the five patterns did
  nothing and nothing in the engine issued hints. `A.get(i, j)` / `A.set(i, j, v)`,
  `v.get(i)` / `v.set(i, x)`, `D.get_diagonal(i)` / `D.set_diagonal(i, x)` and
  `A.get_backing_file()`: indexing (`A[i, j]`) and the `backing_file` attribute do the same.
  The `ENABLE_CUDA` build option (the CUDA code is parked in `experimental/cuda`, not built).
- macOS support: this release is for Linux and Windows (no macOS wheels; a source build on
  macOS is untested).
- `MatrixBase.multiply(other)`: an undocumented alias of `@`; use `a @ b` or `a.matmul(b)`.
- `pc.set_io_streaming_threshold` / `pc.get_io_streaming_threshold`: they changed only what the
  IO trace *said*; whether an operation runs out of core is the engine's decision.
  `pc.last_io_trace()` now reports facts: operand shape/dtype/storage, the kernels the engine
  ran, and `streamed`. The keys `route`, `reason`, `tile_shape`, `queue_depth`, `events` and
  `storage` are gone with the Python planner that produced them.
- `precision_mode`, the lazy expression engine (`LazyMatrix`), `pycauset.cuda` and the `[gpu]`
  extra (CUDA moved to `experimental/cuda`, on hold), the per-class buffer protocol.

### Fixed
- `pc.det` of a matrix with an infinite and a zero pivot is 0 (as NumPy), not nan.
- Ctrl-C stops a sprinkle while it draws and sorts the points.
- `pc.set_backing_dir` onto a file leaves the previous directory in use, in the engine and in
  Python alike.
- A causal matrix that is not transitive raises ValueError naming the violation without copying
  the matrix to NumPy (a large one raised MemoryError).
- `CausalSet(spacetime=...)` accepts only a region from `pycauset.spacetime`.
- `UnitVector(n, i)` takes its size and index as `DenseVector` does (a whole float size, no bool).
- `set_num_threads(n)` gives OpenBLAS at most the physical cores: past them its factorizations
  ran 10-30x slower (`set_num_threads(get_num_threads())` on a hyperthreaded CPU: qr at
  n = 1500 5.6 s against 0.2).
- A closed matrix or vector refuses element reads at its structural zeros too (a closed
  triangle's empty part, a diagonal's off-diagonal and an identity read 0).
- A complex matrix cast to int8, int16 or int32 (`astype`, and every view: `2 * Z`, `Z.T`, a
  window) takes its real part as NumPy and the float casts do: through int64 `nan` and `3e9`
  into int32 were 0 and -1294967296 (NumPy -2^31).
- float16 values from double are rounded once, as NumPy (`astype("float16")`, element writes,
  `fill`, a float16 matrix times a Python float): through float32 they were rounded twice, so
  `1 + 2**-11 + 2**-40` was 1.0 (NumPy 1.001; about 50 in 10^6 values).
- `np.uint16(2) / (-D)` of a float16 diagonal or triangle is `-inf` at the structural zeros, as
  NumPy (`+inf`: the half operand was widened with its factor folded). `pc.dot` and `pc.matmul`
  import a list beside a vector (`pc.dot([1, 2], v)` raised `TypeError`).
- Docs: `pc.save` keeps a plain view (factor, transpose, conjugation) and saves a closure view or
  a slice as its values; a masked array is read as its data and an `np.matrix` operand as an
  array (Differences from NumPy).
- A float or complex `BlockMatrix` casts its stored blocks to its dtype when built: a float64 block
  beside a float32 one made a float32 grid whose element reads, comparisons and slices used the
  float64 values (`BM[0, 0]` 0.1 where the export has 0.10000000149).
- Integer results between 2^63 and 2^64 are exact in `uint64` (`int64 [5, 7] + 2**63`, an int64
  dot, outer, sum or product of 2^63, `matrix_power` of path counts up to 2^64): they raised
  `OverflowError`, though Value Bounds says past 64 bits a result is `int64` or `uint64`.
- `pc.causet(matrix=M, spacetime=st, seed=s)` checks that `M` is the sprinkle of `st` and `s`
  (`ValueError` otherwise; `coordinates()`, regenerated from them, contradicted the order), an
  O(n^2) compare in place of the O(n^3) order check (n = 20,000: 0.1 s, was 12 s).
- Structured matrices broadcast an assignment's right-hand side as NumPy and dense matrices do
  (`T[0:2, :] = np.zeros(4)`, `S[:, :] = np.full(4, 2.0)`, `T[ [0, 1], [3] ] = 0.0`; they raised
  or wrote one row), and an empty selection checks its right-hand side as NumPy does
  (`T[0:0, :] = np.zeros(4)` was refused, `int T[[], []] = inf` accepted).
- `inf` into an integer element raises NumPy's `OverflowError` and `nan` its `ValueError` (both
  were a `ValueError`); a NumPy float scalar raises the same, where an unsigned matrix stored
  0. A NumPy scalar out of a signed dtype's range raises `OverflowError` as in NumPy
  (`int8 M[0, 0] = np.int64(300)` stored 44).
- A uint64 vector with a signed integer matrix (or the reverse) in `@` and `dot` is exact, in
  int64 or uint64 by the value bounds, as matrix @ matrix (it raised "no integer dtype holds both").
- An int64 / uint64 `sum(axis)` past 64 bits raises `OverflowError: sum: a column sum does not
  fit int64` (the message named matmul). `norm`'s page says that the singular-value norms of
  float32 / complex64 input are computed in single precision, and lists their `LinAlgError`
  for an infinite or nan element.
- `sum(axis)` and `mean(axis)` of float16 / float32 / float64 matrices are the same for any
  thread count, as the docs promised (they went through BLAS, whose last bits followed the
  thread count).
- float16 (and complex_float16) `T @ T` of two `TriangularMatrix` is a `TriangularMatrix`, as for
  float32 / float64 (it was dense, so `matrix_power` of a float16 triangle stored its zeros).
- float16 `(M * inf).sum(axis)` and `(M * inf) @ v` read the view's values (`[inf, nan]` as NumPy;
  the factor was applied after the sum, `[inf, -inf]`); a structured float16 view keeps its
  structural zeros there.
- `(identity(n, "float16") * 2) @ B` keeps the identity's zeros structural (`2 * B`, as float32
  and float64): it was written out dense, so an `inf` in B gave nan off the diagonal.
- `matrix_power(s * I, k)` and `(s * I) @ (s * I)` of a float64 / complex128 `IdentityMatrix` stay
  an `IdentityMatrix` when the composed factor leaves the double range (`2.0**600 * I` squared:
  `inf`; `2.0**-600 * I`: 0); they were a `DenseMatrix` or a `DiagonalMatrix`, with the same values.
- `u.conj()` of a complex `UnitVector` reads `0 - 0j` at its zeros, as NumPy's conjugate (it read
  `0 + 0j` there; values were equal, only `np.signbit` told), in every route: elements, export,
  copies and the operations that read it.
- `(inf * S).astype("float32")` of a skew-Hermitian matrix raised "Diagonal of an antisymmetric
  matrix must be zero"; it gives the antisymmetric matrix `.copy().astype` gives.
- `(C * 0.5).astype("uint64")` of a float view over a causal matrix (or `0.5 * (C + C.T)`) keeps
  its class, as for every other dtype (it was a `DenseMatrix`).
- Assigning an array to part of a structured matrix (`S[0, :] = arr`, `T[mask] = arr`) casts it as
  for a dense matrix (NumPy's `astype`): a complex array into a real matrix keeps the real part
  with `ComplexWarning` (it raised `TypeError`), integers wrap as in NumPy.
- An element write of a NumPy scalar or 0-d array casts as NumPy does (`uint8 M[0, 0] =
  np.int64(-1)` stores 255, a complex one into a real matrix keeps the real part with
  `ComplexWarning`); they raised. Python numbers keep NumPy's rules (`-1` raises).
- `eigvals_skew` / `eig_skew` of a matrix with an infinite element raise LinAlgError (they returned
  nan).
- Linux: `os.fork()` (or `multiprocessing` with fork) while another thread was in a PyCauset call
  that uses BLAS (`solve`, a dense `A @ B`, ...) left that call waiting forever, and the
  interpreter did not exit while a daemon thread was in one: OpenBLAS stops its worker threads
  before a fork and at exit. A fork and the exit now wait for the BLAS call in progress.
- Linux: a killed process left its temporary backing files (`*.pycauset-tmp`, tens of GB
  for a large causal set) in the backing directory. A temporary file's name is removed once it is
  mapped, so its space comes back when the process ends, however it ends.
- `eigvals_arnoldi` of the zero matrix returns zeros (it raised "TridiagEigen: eigen
  decomposition failed" from n = 3); of a triangular, diagonal or identity matrix, its diagonal
  entries exactly (the causal matrix, every eigenvalue 0, gave "converged" values of modulus
  0.09-6.4). `k` and `m` must be integers (2.5 and "2" were accepted), `tol` positive and
  finite (0, negative or nan reported "did not converge"). The docstring states what `tol`
  guarantees for a non-normal matrix.
- Matrix-vector products of stored symmetric, antisymmetric, Hermitian and transposed
  triangular matrices are deterministic: repeated products differed in their last bits (the
  parallel tasks' partial sums were combined in an order that depended on thread timing), and
  so did `eigvals_arnoldi` of such a matrix.
- `pc.materialize` computes a deferred product (`C @ C`, `A @ B`) instead of returning it still
  pending.
- `astype` of a view over a causal matrix's bits (`(C - C.T).astype("complex_float32")`) keeps
  its structure (it came back dense: twice the memory of the packed result).
- `CausalSet` validation counted two-step paths in uint8 and accepted intransitive orders
  with 256 or more such paths.
- `pycauset.sum` returns `int` for integer/bool inputs (exact), `float` for real, `complex` for
  complex (was always `complex`).
- Many silent wrong results, among them: integer scalar
  multiplication, `C + C.T` dropping the lower triangle, views ignored by `.get`, writes and
  several kernels, int64 precision in matvec and element-wise ops, false links in
  `CausalSet.links()`.

## [0.6.1] - 2026-08-28

### Added
- `pinv`: Moore-Penrose pseudoinverse (normal-equations baseline + NumPy SVD fallback).
- `load_matrix(path)`: alias of `load`.
- `svdvals`, `matrix_rank`, `matrix_power`, `outer`: NumPy-equivalent linalg
  operations, each with structural shortcuts where a closed form exists (rank of
  identity/diagonal/triangular, power of identity/zero/diagonal, norm of identity/zero).
- `bitwise_and`, `bitwise_or`, `bitwise_xor`, `bitwise_nand`, `bitwise_nor`,
  `bitwise_xnor`: elementwise logic operations on bit matrices/vectors, always returning
  a bit structure (DenseBitMatrix/BitVector).
- `cross`: 3D cross product.
- `vecdot`: conjugate dot product (complex-aware inner product).
- `symmetric(data)` and `antisymmetric(data)`: validated constructors for symmetric
  (`A == A.T`) and anti-symmetric (`A == -A.T`) matrices. Float input produces a native
  `SymmetricMatrix`/`AntiSymmetricMatrix` with packed upper-triangle storage (roughly 2x
  smaller than dense); integer/bool input produces a dense matrix with
  `is_symmetric`/`is_anti_symmetric` asserted (exact storage, no packing in R1).
- `diagonal(data)`: constructs a `DiagonalMatrix` from a 1D vector of entries or a 2D
  square matrix (extracting its diagonal).
- `det` and `rank`: NumPy-compatible aliases for `determinant` (`np.linalg.det`) and
  `matrix_rank`.
- Complete per-operation support-status registry (`OpRegistry`) now covering the vector
  and vector-scalar ops (`dot`, `add_vector`, `subtract_vector`, `outer`, `add_scalar`,
  `mul_scalar`) in addition to the matrix ops.
- `LICENSE` (MIT) and `THIRD_PARTY_NOTICES.md` (Eigen MPL2, OpenBLAS BSD, pybind11 BSD,
  googletest BSD, build-time deps, CUDA-not-bundled).
- GitHub Actions CI matrix (`ci.yml`): Windows / macOS / Linux on Python 3.12.
- Benchmark harness (`benchmarks/bench.py`, `benchmarks/plot.py`) with graphs, and the
  out-of-core RAM-limit demo (`benchmarks/bench_ram.py`).
- `bool`: alias for the `bool_` dtype token (both normalize to `"bool"`). `pc.bool`
  now resolves and is star-exported; `bool_` remains for back-compat.
- `zeros`/`ones`/`empty` no longer require `dtype=`. With no dtype they return a
  dtype-deferred wrapper that resolves to `int32` on first use (or to the dtype of
  the first written value); a still-typeless `empty` raises on read/use.
- `dot(a, b)` now accepts matrices and matches `np.dot` semantics (vector-vector
  scalar, matrix-matrix matmul, matrix-vector / vector-matrix products).
- "constant" structure registered in the properties/structure system
  (`is_constant` + `constant_value`); `ones` without a dtype carries it.
- Everyday-use scenario tests (`tests/python/test_everyday_scenarios.py`), each
  exercised in at least two ways and cross-checked against NumPy, plus a findings
  note (`documentation/internals/FINDINGS_EVERYDAY_SCENARIOS.md`) and a scenario
  benchmark script (`benchmarks/scenario_benchmarks.py`).

### Fixed
- Fixed Linux memory detection: `MemoryGovernor` used `sysinfo().freeram`
  (MemFree), which excludes reclaimable page cache and reads artificially low
  right after a build, so `can_fit_in_ram()`/`request_ram()` wrongly routed small
  and bit-matrix operations to disk/streaming (`test_ram_backed_small_object`,
  `test_scalar_optimization`, `test_scale_first_bit_guard` failures on Linux). It
  now reads `MemAvailable` from `/proc/meminfo`, with a `sysinfo()` fallback.
- Fixed a use-after-free in the memory governor: `PersistentObject`'s destructor
  never unregistered the object from `MemoryGovernor`, so its LRU accumulated
  dangling `PersistentObject*` entries and `evict_until_fits()` dereferenced them via
  `spill_to_disk()` under memory pressure. This caused intermittent constructor
  crashes (Linux SIGSEGV, macOS SIGBUS) during the large-allocation stress test.
  `~PersistentObject()` now unregisters.
- Bool/bit matmul no longer raises `Unsupported matrix multiplication types`:
  `DenseBitMatrix @ TriangularBitMatrix` and `TriangularBitMatrix @ DenseBitMatrix`
  now promote to a dense `int32` result (bit x bit counting semantics).
- Cubing a causal matrix now works: `TriangularIntegerMatrix x TriangularBitMatrix`
  and `TriangularIntegerMatrix x TriangularIntegerMatrix` matmul are supported
  (native `int32` result), so `(C @ C) @ C` and `matrix_power(C, 3)` no longer throw
  `Unsupported matrix multiplication types`.
- `TriangularIntegerMatrix` (the result of `C @ C`) now exports to NumPy as
  `int32` instead of raising `TypeError: data type 'triangularinteger' not
  understood`.
- Dense mixed-dtype matmul now works via a general promotion fallback:
  `int32 @ float64`, `float64 @ int32`, `int32 @ TriangularBitMatrix`, and
  `float64 @ TriangularBitMatrix` (and their reverses) no longer raise
  `Unsupported matrix multiplication types`.
- `matrix_power(C, k)` keeps triangular causal-matrix powers triangular (it no
  longer densifies to a dense `IntegerMatrix` for some powers).
- `dot(vector, matrix)` returns a 1-D vector like `np.dot` (previously a
  transposed `(1, n)` row vector).
- Wide mixed-integer matmul now promotes to the wider type instead of raising:
  `int8 @ int16`, `int64 @ int32`, `uint8 @ uint16`, `uint32 @ int32` (promotes to
  `int64`), and other mixed-width integer combinations all work via a generic
  integer fallback kernel.
- `norm(matrix, ord=2)` now returns the spectral norm (largest singular value); it
  previously returned the Frobenius norm for `ord=2`.
- `np.asarray(IdentityMatrix)` no longer raises `TypeError: data type 'identity' not
  understood`; identity matrices export as float64.
- Structural shortcuts now trigger for native structural types: `matrix_rank` of an
  `IdentityMatrix`/`DiagonalMatrix` uses a closed form instead of an SVD.
- `SymmetricMatrix`/`AntiSymmetricMatrix` (present in the native core but previously
  unreachable from Python) are now integrated end to end: recognized by the structure
  system (no longer "general"), exported to NumPy without `TypeError: data type
  'symmetric' not understood`, routed through a dense float64 fallback in `matmul`
  (no longer `Unsupported matrix multiplication types`), and round-tripped by
  `save()`/`load()` (no longer `Unknown matrix type: None`).
- Documentation/export completeness: `dot`, `load`, `load_matrix`, `to_numpy`,
  `set_export_max_bytes`, `CausalSet`, and `TriangularMatrix` were documented and
  callable but missing from `__all__`, so `from pycauset import *` dropped them; they
  are now exported. Reference pages were added for `cross`, `determinant`,
  `matrix_power`, `matrix_rank`, `outer`, `qr`, `svdvals`, `trace`, `vecdot`, the six
  `bitwise_*` ops, and `DiagonalMatrix`.
- `CausalSpacetime` is documented at its real location (`pycauset.CausalSpacetime`, a
  native abstract type with no R1 constructor/methods), not the non-existent
  `pycauset.spacetime.CausalSpacetime`.
- Removed a leftover `std::cerr` debug print in `MemoryMapper` that spammed
  "mmap success: ..." on every memory mapping.
- Fixed a macOS bug where `:memory:` matrices had no file descriptor (macOS has no
  `memfd_create`), so `TriangularBitMatrix` random generation crashed with
  "File descriptor invalid" in `map_region()`. macOS now uses POSIX `shm_open` to give
  anonymous memory a real fd, matching Linux's `memfd` behavior.
- Dense `float64` `solve` and `lu` now route through LAPACK (`dgesv`/`dgetrf`) instead of
  a naive scalar Gaussian elimination; this also made the float64 path consistent with the
  float32 path and with NumPy's singularity behavior.
- `matrix([[1+2j, …]])` (complex *list* input) now constructs a real complex matrix
  (`ComplexFloat64Matrix`) instead of a broken abstract `Matrix` with no dtype.
- `matrix(ndarray, backing_file=…)` no longer silently returns an in-memory matrix; it
  raises a clear `TypeError` directing users to `save()`/`load()`.
- SIMD kernels are baseline-safe: `-march=native` removed and per-function
  `__attribute__((target(...)))` added, so built binaries no longer crash with an illegal
  instruction on CPUs without AVX2/AVX-512.
- Eigen decomposition correctness across a `save()`/`load()` round-trip is now pinned.

### Changed
- Integer overflow policy is now documented and explicit: elementwise integer arithmetic
  wraps silently (C/NumPy two's-complement semantics), while `matmul` reductions raise
  `OverflowError`. (Previously the docs promised "hard error everywhere" but only `matmul`
  actually enforced it.)
- `__all__` no longer star-exports internal native machinery (`LazyMatrix`, `lazy_*`,
  `MemoryGovernor`, `IOAccelerator`, `OpContract`, `OpRegistry`, `get_storage_root`,
  `set_storage_root`, `make_coordinates`, `sprinkle`). These stay reachable as
  `pycauset.<name>` for advanced use, but are no longer presented as public API.

### Performance
- `DenseBitMatrix x TriangularBitMatrix` matmul now uses a popcount kernel instead
  of a naive element loop (~15x faster at n=256).
- `C @ vector` matvec for `TriangularBitMatrix` now uses scale-first kernels that
  iterate the set bits (beats NumPy's dense int64 matvec by ~30x at N=5000).
- R1 goal restated to allow targeted optimization of correctness-first paths where a
  naive fallback is egregiously slow relative to NumPy.
