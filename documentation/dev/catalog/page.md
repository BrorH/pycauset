# The bug catalog: findings from checks the project's own tests did not make

The project's bug catalog (it began as R1.md queue item 9). One list. Entries are cited by number ("catalog 424"). Every entry is **fixed** (with its regression test), **open**,
or **accepted** by the maintainer (with the date). Nothing is explained away: a surprise is a
defect in the code or in the docs until one of those three words stands next to it.
Reproducers named `verify_repro/...` are in git: `git show review-archive:review/verify_repro/...`.

Sources: **L** the large-size passes (`tests/atlas/large.py`, `tests/scale/`), **U** the
docs-only user trial (an agent that read only the user-facing docs; scripts in the session's
scratchpad, not kept), **F** the random comparison against NumPy, **M** the maintainer's own
use, **C** the second-round causal-set trial, **T** deliberately broken kernels (does the suite notice).

## What the existing tests did and did not cover (found 2026-12-05)
- The atlas (every operation x dtype x structure x view, "about 70,000 combinations, none
  wrong") compares values on **16 x 16** operands with integers 1..4 and floats in eighths.
- The timing pass runs the same cells at n = 1024 / 384 and **never compares the values**.
- `benchmarks/causal.py` (the 42 workload rows) times results and **never compares them**.
- Out-of-core tests run on 64 x 64 and 97 x 53 matrices.
- The speed gate times same-dtype operands at two sizes only.
So nothing compared values at the sizes the project makes its claims for. `tests/atlas/large.py`
and `tests/scale/` now do; they are not in the default gate (minutes) and run before a release.

## Wrong results
| # | Source | What | State |
|---|---|---|---|
<!-- rows: wrong-results -->

| 40 | C | **BlockMatrix integer arithmetic wraps silently**: a grid's dtype is fixed at construction and results are cast into it (int8 blocks of 100: `B + B` exports -56, `B * B` 16, `B @ B` 32; int32 2**30 * 3 wraps; powers of a block grid of `chain(100).C` wrong from the 8th). Element reads, export and save / load give different answers. `causet/r_block_int8.py`, `r_block_wrap2.py` | fixed (integer leaves keep their wider evaluated dtype; float casts unchanged): `test_block_integer_results_do_not_wrap`. Residual, documented: an integer result's `dtype` is the operands' until the block evaluates (maintainer question 40) |
| 41 | C | **`pc.symmetric` / `pc.hermitian` / `pc.antisymmetric` misread a structured input**: the mirrored half is read as a copy of the stored half. `pc.symmetric(0.5 * (C - C.T))` is accepted and returns a symmetric matrix; `pc.hermitian(0.5j * (C - C.T))` (the Pauli-Jordan matrix) is refused as "not Hermitian". Dense input is right. `causet/r_structured_from_lazy.py` | fixed (the check reads the transpose through the class's own transpose()): `test_structured_constructors_read_the_mirrored_half_of_a_structured_input` |
<!-- rows: wrong-results-2 -->
## Errors where the call should work
| # | Source | What | State |
|---|---|---|---|
<!-- rows: errors-where-the-call-should-work -->

| 48 | C | `matrix_power` raises OverflowError when an intermediate square passes 2^63 though the result fits (`matrix_power(chain(70).C, 68)`, whose largest entry is 68; k = 70 is the zero matrix); the matmul page says 64 bits, the matrix_power page lists no OverflowError. `causet/r_matrix_power_overflow.py` | fixed (when an intermediate square overflows, a non-negative integer operand is powered again with capped intermediates, exact wherever the result fits; squaring stays first, the capped route is 2-3x slower): `test_matrix_power_exact_when_only_an_intermediate_power_passes_64_bits`. Operands with negative entries still raise on an intermediate that passes 64 bits (their entries can cancel, so no cap is exact): documented on the matrix_power page (Raises), as NumPy's wrapping is not an option |
| 49 | C | Sprinkling into `MinkowskiDiamond(d)` for d >= 14 takes seconds to forever (rejection sampling from the box; acceptance 4e-9 at d = 20), without a warning or limit; the docs say any d >= 2. `causet/t1_dims2.py` | deferred (maintainer 2026-12-05: high dimensions are not R1); the MinkowskiDiamond page states the practical limit (measured: 1,000 points 0.01 s at d = 8, 1.2 s at 12, 3.6 s at 13) |
<!-- rows: errors-where-the-call-should-work-2 -->
## Documentation
| # | Source | What | State |
|---|---|---|---|
<!-- rows: documentation -->

| 53 | C | Docs: the Myrheim-Meyer estimate is called "unbiased"; it has a small positive finite-n bias (d = 4, n = 100: 4.027 +- 0.003 over 6,000 seeds; gone by n = 400), expected from inverting a convex function. `eigvals_skew` / `eig_skew` promise "exact pairs, +i first": pairs agree to 1e-14 and repeated eigenvalues are not paired. A synthetic set reports a spacetime and a density though nothing was sprinkled. `set_num_threads` / `get_num_threads` are missing from `dir(pc)`. | fixed: the estimate's small positive bias stated (53a), the skew eigenvalue pairs (53b, `test_skew_eigenvalues_order_and_pairs`), what a set from a matrix reports (53c), `dir(pycauset)` lists the native names (53d, `test_dir_lists_the_native_names_reached_through_getattr`) |
## Design choices to confirm (documented, surprising to a NumPy user)
| # | Source | What | State |
|---|---|---|---|
<!-- rows: design-choices-to-confirm -->

## Speed outside the gate (the user trial's rough timings, 20 threads)
Slower than NumPy: single-element reads and writes 6-13x; fancy indexing `A[idx][:, idx]` 5-20x;
`A.T @ A` at n = 2000 1.6x; `A > B` at n = 200 4.7x; `sum(axis=0)` at n = 200 3.3x; save + load of
a 2 x 2 5.5x; everything at 2 x 2 2-15x (microseconds a call). To be measured properly (item
9(d)) before any is acted on.

## Also to confirm (from the random trial)
| # | Source | What | State |
|---|---|---|---|
<!-- rows: also-to-confirm -->

## The large-size pass (`python -m tests.atlas.large`, 2026-12-05, n = 1030 / 386)
25,386 cells: 16,417 ok, 164 wrong, 1,086 raise as NumPy does, the rest not offered. The 164,
each group examined by hand:
- `det` 120: finding 2 (nan). Re-run on the fixed build: 14 left, all determinants beyond double range where both libraries give inf with an imaginary part whose sign is rounding noise (the sign's 1e-19 imaginary part times inf), or NumPy's float32 det overflows where PyCauset's is finite (4e153). Not defects; open (the pass).
- `eigvals` 6: ill-conditioned test matrices (entry 26, withdrawn). Not a defect; open (the pass).
- `pinv` 23 and `lstsq` 10, all strict triangles: the test matrix has singular values decaying
  smoothly to 1e-13, so its numerical rank depends on the cutoff (PyCauset's Moore-Penrose
  residual 1e-5, NumPy's 5e-4). Not a defect; the pass needs a singular matrix with a clear
  gap there. open (the pass).
- `dot` 5, float16: PyCauset -168.25, NumPy's float16 accumulation -168.2, exact -168.266.
  PyCauset is the closer one. Not a defect; the pass's oracle is too coarse there. open (the pass).

## Unexplained, to reproduce
- The engine suite once showed 70 failures (bulk readers, vector views, copies) while another
  process had exhausted the machine's memory (the random tester, 52 GB committed), and none
  in the next run. The tests may assert RAM placement that changes under memory pressure, or
  the engine may misbehave there. open: run the suite with memory deliberately short.

## Not found
The random trial (about 135,000 programs of 2-6 steps, sizes mostly 0-7 plus block boundaries
up to 1025): no interpreter crash, no hang, no nondeterminism, no operation that modified its
input, no result aliasing its source; 6,000 derived-cache cases and 4,000 structured-write
cases clean. The user trial: every snippet of 17 guides runs; causal-set results (n = 1500)
and Pauli-Jordan spectra (n = 1200) agree with NumPy recomputation.

## Third round: large sizes, every thread count, file-backed (2026-12-05 night, Windows)
~3,000 random programs at n = 200-6000 (ops, structured sweeps over every thread count 1-20,
file-backed, linear algebra, round trips, indexing, lazy, multi-threaded Python): **no wrong
value, no thread-count dependence, no last-element or padding error, file-backed results
identical to RAM.** Reproducers in `verify_repro/large/`.
| # | Source | What | State |
|---|---|---|---|
<!-- rows: third-round-large-sizes-every-thread -->

## Questions for the maintainer (from the drafted fixes; the conservative choice is applied)
- **22**: `pc.antisymmetric(int8 [[0, -128], [-128, 0]])` passes NumPy's own check (`a == -a.T`
  holds under wrapping), but the class cannot hold -128. Applied: OverflowError, as an element
  write. The alternative is ValueError ("not antisymmetric").
- **36f**: `M == None` is False (Python's identity answer), so `if M == None:` does not build a
  matrix and then raise in `bool()`. NumPy compares elementwise (an all-False array). Applied:
  no change.
- **40**: a block result's integer `dtype` is the one its operands' dtypes give until the block
  evaluates (then the evaluated, possibly wider one); values are always exact. The alternative
  is an exact `dtype` from the start (evaluate when `dtype` is read, or a binding that resolves
  it from the leaves' extremes). Applied: lazy.
- **44b**: `eigvals_arnoldi` on a dense non-normal operand returns backward-stable but possibly
  meaningless values (the docs say so). Add a warning when the operand is not exactly symmetric
  or antisymmetric? Applied: no warning.
- **44d**: `k > n`: `eigvals_arnoldi` raises ValueError, `eigvals_skew` returns `min(k, n)`
  values. Make them agree (which way)? Applied: each keeps its behaviour, documented.
- **52a**: should `pc.matrix` accept a grid of 2-D NumPy arrays as a block grid (a new route)?
  Applied: refused in words ("make each block a PyCauset matrix").
- **52c**: zero-size blocks: applied, allowed in both directions (a grid empty as a whole is
  refused). The alternative refuses empty blocks everywhere.

## Fourth round: random chained operations at new sizes (2026-12-06 night, Linux VM, snapshot 0ec4cde)
22,978 random programs of 3-6 steps (101,662 compared steps) at n = 0-1500 incl. 63/65, 127/129,
255/257, 511/513, 1023/1025, threads 1-4 (changed mid-chain), every core dtype and class, plus
sweeps of lazy products, causal closures, 9,000 stepped slices and large linear algebra: **no
crash, no hang, no input modified, no wrong integer value.** Reproducers and the fuzzer
(`chain.py --seed N`) in `verify_repro/chains/`. New routes to known entries: 34, 35, 36 (`v.T`:
seven more), 38 (about 25 hits), 24b (a principal window), 8 (`pc.diag(list)` of int64 values).
| # | Source | What | State |
|---|---|---|---|
<!-- rows: fourth-round-random-chained-operations-at -->

## Fifth round: object lifecycle and error paths (2026-12-06 night, Linux VM, snapshot 0ec4cde)
Pickle / copy / deepcopy of 17,772 objects (14 classes, 15 dtypes, 10 views), multiprocessing
fork / spawn / forkserver, save/load of 11,500 cases, 4,410 corrupted files, file-backed
matrices at threshold 1 byte (1,169 random programs), 4,804 bad-argument calls, 106 Ctrl-C runs:
all right except the rows below. Reproducers: `review/verify_repro/lifecycle/` (`m_*.py`).
| # | tag | finding | status |
|---|---|---|---|
<!-- rows: fifth-round-object-lifecycle-and-error -->

New routes to known rows: catalog 7 (pybind dumps from `M.get(1.5, 0)`, `pc.causal_matrix(2**70)`,
`seed="x"` / -1 / 2.5, `pc.zeros(2**70)`, `M.astype(None)`, `M.hint(None)`, `v.dot("abc")`, ...);
catalog 46 (no payload checksum for matrices other than causal sets: 84 of 111 payload bit flips
loaded silently with changed values); catalog 35 (copy / deepcopy / pickle of a complex_float16
`IdentityMatrix` view gives complex_float32).


## Sixth round, tester C: indexing, element access, iteration (2026-12-06 night, snapshot b1598ca)
About 26,000 random read keys and 11,000 writes over every class, dtype and view (sizes 0-3000,
400 seeds file-backed), 6,720 structured masks, 1,497 aliasing chains, 8-thread reads and
4-6 writer threads, Python subclasses, the new fast path's speed: fine except the rows below.
Reproducers: `review/verify_repro/indexing/min_all.py`.
| # | tag | finding | status |
|---|---|---|---|
<!-- rows: sixth-round-tester-c-indexing-element -->

### Seventh round, tester D (causal sets; snapshot at b1598ca; `review/verify_repro/causet2/min_findings.py`)

| # | Id | Finding | Status |
|---|---|---|---|
<!-- rows: seventh-round-tester-d -->

### Eighth round, tester F (element-wise, reductions, promotion; snapshot at 07427c5; ~495,000 fuzz cases; `review/verify_repro/elementwise/f01..f13`)

| # | Id | Finding | Status |
|---|---|---|---|
<!-- rows: eighth-round-tester-f -->
### Ninth round, tester E (linear algebra and reductions; snapshot at b1598ca; ~218,000 sweep cases, n up to 1500; `review/verify_repro/linalg_e/r_*.py`)

| # | Id | Finding | Status |
|---|---|---|---|
<!-- rows: ninth-round-tester-e -->

New routes to known findings (tester E): 67, complex lazy products (`pc.sum(A @ B)`, `x @ A`, n = 257) differ in the last bits between 1 and 2 / 4 threads, real ones do not; an eager float64 `A @ B` at n = 255 is thread-dependent through OpenBLAS (see 117). 69, `cond([[inf]])` with p None / 2 / -2 raises "SVD did not converge" (NumPy inf). 72, `zeros((0, 0)).sum(axis=0)` and `vector(0) @ zeros((0, 0))` (fixed with 72). 57, the "no integer dtype holds both" error also for empty operands. Covered and fine: every factorization's values, exceptions and dtypes over 20 operand kinds x 15 dtypes x views at n = 0-3, 31-33, 255-257; n = 600 / 1500 timings (nothing over 3x NumPy); exact closures and matrix powers; integer limits.

### Tenth round, tester G (bitwise, BlockMatrix, persistence, corrupt files; snapshot at 56f6942; ~76,000 cases, threads 1 / 2 / 4; `review/verify_repro/bitblock_g/`)

| # | Id | Finding | Status |
|---|---|---|---|
<!-- rows: tenth-round-tester-g -->

Covered and fine (tester G): ~36,000 bitwise cases bit-exact (every op, bool and the 8 integer dtypes, every class, views, sizes to 4097 and vectors to 100,129); ~15,600 random BlockMatrix grids against the assembled matrix; ~13,400 persistence round trips (19 kinds x 15 dtypes x 16 views, RAM and file-backed, pickle 2 / 5, npy / npz, convert_file); 7,498 corrupt files: no crash, no hang, clean errors.

### Eleventh round, tester H (what the documentation promises; snapshot at 3c2d23e+; 348 code blocks on 132 pages, 260 run; `review/verify_repro/docs_h/REPORT.md`, `final_repro*.py`)

| # | Id | Finding | Status |
|---|---|---|---|
<!-- rows: eleventh-round-tester-h -->

Covered and fine (tester H): every code example runs and its shown outputs match; every documented signature matches; an LA sweep of 15 dtypes x 7 classes x views x n 0, 1, 2, 17, 65; element-wise and matmul class rules, bitwise, reductions, the derived cache, IO, settings, causal sets, visualisation to files; threads 1 / 2 / 4; speed within ~1.5x of NumPy.

### Twelfth round, tester I (in-place operators, aliasing, mutation after the fact; snapshot 6 at 11bd03c; ~80,000 driver cases plus ~10,000 hand-sweep cases, threads 1 / 2 / 4, n 0 to 3000; scripts in the session scratchpad testI/, `f01_eigvals_after_T.py`, `f02_block_alias.py`)

| # | Id | Finding | Status |
|---|---|---|---|
<!-- rows: twelfth-round-tester-i -->

Covered and fine (tester I): augmented assignment with all 13 operators against every class, dtype and right-hand side kind (Python / NumPy scalars, ndarrays, lists, self, self.T, -self, self[::-1]); mutation of 11 source kinds under 42 derivations and 28 write kinds, including self-aliasing writes (`A[...] = A.T`, `A[1:] = A[:-1]`, `A[::-1] = A`, fancy self-copies), checked against never-written twins over 14 read routes; COW copies at n 1000-1547 in RAM and file-backed; writes into views; lazy products and causal closures read after writes into their operands; save over a mapped file; Python threads; atomicity of failed writes (19, 87, 88 hold); copy / deepcopy / pickle independence. Known 116 seen again (`v op= v.T`). A transient "Export to NumPy would not fit in free RAM" under the other tester's memory load did not reproduce.

### Twelfth round, tester J (memory limits, file-backed storage at scale, mixed-dtype chains through them; snapshot 6; ~7,000 save / load round trips, 15 mixed-placement chains of 1,500-2,500 steps, 1 GB scale, a 60 MB tmpfs for full-disk cases; threads 1 / 2 / 4; scripts in the session scratchpad testJ/)

| # | Id | Finding | Status |
|---|---|---|---|
<!-- rows: twelfth-round-tester-j -->

Covered and fine (tester J): backing files only in the backing directory (strace of a full workload), deleted with the last object, swept at import / set_backing_dir / exit and after kill -9; 17 full-disk cases with a clean MemoryError and nothing left; mixed placement chains (RAM / file / loaded / reserve) bit-identical to RAM twins and right against NumPy; 1 GB float64 and int8 -> complex64 chains, a 60,000 causal matrix with save / load; 6,680 + 378 save / load round trips over 14 classes x 15 dtypes x 10 views, two loads of one file, saving over a mapped file, deleting a loaded file; cached values never stale; block sidecars replaced; Ctrl-C leaves no file.

### Thirteenth round, tester L (conversions, pickling and copies, construction from Python data; snapshot 7 at 9ead6a5-; scripts in the session scratchpad testL/)

| # | Tester's id | Finding | Status |
|---|---|---|---|
<!-- rows: thirteenth-round-tester-l -->

### Thirteenth round, tester K (NumPy interoperability, array-like inputs; snapshot 7; ~6,000 constructor, 33,000 operator, 192,000 element-wise, 8,000 indexing, 12,000 NumPy-function cases, 700 .npy / .npz files; threads 1 / 2 / 4; `REPORT.md` and scripts in the session scratchpad testK/)

| # | Tester's id | Finding | Status |
|---|---|---|---|
<!-- rows: thirteenth-round-tester-k -->

Covered and fine (tester K): constructors over 16 input layouts (F order, strides, byteswapped, unaligned, read-only, broadcast) and every NumPy dtype; operators with ndarray operands in 11 layouts, NumPy scalars of every type and 0-d arrays on both sides; exports to the 14 numeric dtypes match NumPy's astype; NumPy integer keys, masks and slices; dtype discovery for mixed NumPy scalars; complex division including subnormal and huge values; 700 .npy / .npz files bit-exact.

### Fourteenth round, tester M (indexing, assignment, iteration; snapshot 8 at a8afc9f; ~90,000 reads compared bit for bit with the export, ~100,000 dense and ~300,000 structured writes against a NumPy mirror with live views and lazy results; threads 1 / 4; scripts in the session scratchpad testM/)

| # | Tester's id | Finding | Status |
|---|---|---|---|
<!-- rows: fourteenth-round-tester-m -->

Covered and fine (tester M): reads with every key kind (integer scalars of every NumPy type, slices with steps to +-2^40, int arrays of every int dtype, lists, pc vectors, 1-D and 2-D masks, `...`) on every class and view, n 0 to 4097 and vectors of 1e6 + 3; dense writes with broadcasting, out-of-range values and up to 4 live views (no leak, refused writes atomic); structured writes (mirror rules, refusals); bit-packed bool across word boundaries; writes under 14 live lazy results; reads bit for bit the same on 1 and 4 threads; element / iteration / fancy speeds within 1-4x NumPy.

### Fourteenth round, tester O (linear algebra, second round; snapshot 8; ~100,000 cases a size at n = 0-5 and ~4,500 at 31-257 over every linalg function, class, view, factor and dtype, with ill / rank-deficient / nan / inf input; 19,000 cache-invalidation and 136,000 derived-view checks; n = 1025-4097 against NumPy on 1, 2 and 4 threads; scripts in the session scratchpad testO/)

| # | Tester's id | Finding | Status |
|---|---|---|---|
<!-- rows: fourteenth-round-tester-o -->

Covered without a finding: error parity and result dtypes for every dtype; vector functions and norms to n = 4097; decomposition properties to n = 257; singular structured inputs; BlockMatrix errors; matrix_power edges; skew eigen functions; Arnoldi to n = 1025. NumPy's own svd / pinv hang on subnormal-scaled or non-finite complex input (it limited the oracle only).

### Fourteenth round, tester N (lazy expression chains; snapshot 8; 101,600 random expression trees, 1.65M nodes over every class, dtype and scalar kind, n = 1-1000, threads 1 / 2 / 4, each node against NumPy and lazy against eager (`_set_lazy(False)`); scripts and repros in the session scratchpad testN/, a tree replays with `tf.py --seed N`)

| # | Tester's id | Finding | Status |
|---|---|---|---|
<!-- rows: fourteenth-round-tester-n -->

Covered without a finding: lazy-product reordered forms (`P @ x`, `x @ P`, `P.T @ x`, sums, trace, max, mean, norm) against the materialized product over float32 / float64 n = 257 with inf, nan and 1e38; lazy `C @ C` counts; factor-view folding (only the documented overflow and underflow); documented TypeErrors; Python int defaults and value-range widening; float16 accumulation in sum and mean.

### Fifteenth round, tester P (causal-set layer, second round; snapshot 9 at b805721; 1,500 random sets against a brute-force oracle, 600 relabelled / viewed sets, n = 1000-5000 on 1 / 3 / 4 threads and RAM / mapped, sprinkling statistics d = 2-9, save / load, Pauli-Jordan operators, every guide code block; `REPORT.md`, `repro_all.py` and scripts in the session scratchpad testP/)

| # | Tester's id | Finding | Status |
|---|---|---|---|
<!-- rows: fifteenth-round-tester-p -->

Covered without a finding: links, intervals, longest chain (tie rule), layers, relation fraction, Myrheim-Meyer, chain / antichain tests and coordinates against brute force on 1,500 sets n = 0-129; windows, step views, transposes, permutations; exact counts for product orders, chains, antichains and the Boolean lattice to n = 5000, thread- and storage-independent; validation fuzz; sprinkling statistics; seeds; ~70 save / load round trips, pickle, deepcopy, bit flips; Pauli-Jordan spectra and W, `compute_k` on unaligned views; plots (HTML only) against links and C.

### Fifteenth round, tester Q (element-wise, comparisons, bitwise, broadcasting, promotion, second round; snapshot 9; ~115,000 fuzz cases over every class incl. closures and vectors, 15 dtypes, 26 Python and 10 NumPy factors, scalar / ndarray / pc partners, n = 0-1000; threads 1 / 4 bit-identical; ~80 timings at n = 3000; `REPORT.md`, `fzQ.py` and r1-r6 repros in the session scratchpad testQ/)

| # | Tester's id | Finding | Status |
|---|---|---|---|
<!-- rows: fifteenth-round-tester-q -->

Covered without a finding: values, dtypes (no wrapping, NEP 50 scalars, 8/16-bit integer division to float32), shapes and unchanged inputs over + - * /, comparisons, bitwise (nand / nor / xnor too), in-place and unary ops; the bitwise grid over classes and integer dtypes; no wrong integer values; every timing within 5x of NumPy except 218 (uint8 - uint8 4.0x, int64 + uint64 3.5-4.7x, float16 + * 3.4x on one thread).

### Fifteenth round, tester R (persistence second round, threads and determinism; snapshot 9; 474 persistence fuzz cases over 19 classes x 15 dtypes x 16 views, 480 corrupted files, 1,069 determinism workloads on 1-4 threads, 45 operations from 4-8 Python threads, 17,000 `set_num_threads` calls, spawn / fork workers, Ctrl-C at 21 operations; scripts `t*.py` and repros `r*.py` in the session scratchpad testR/)

| # | Tester's id | Finding | Status |
|---|---|---|---|
<!-- rows: fifteenth-round-tester-r -->

Covered without a finding: save / load / re-save of every class, dtype and view, npy / npz, convert_file, astype; copy-on-write between loaded objects and the file; derived values across save / load and writes; corrupted files (no crash, verify never loads different values); odd paths; CausalSet and BlockMatrix; lazy results saved after operand writes; spawn workers; reserve and threshold placement; bit-identical sums, norms, dot products, element-wise chains and causal counts across 1-4 threads; shared objects from several Python threads; `set_num_threads` during work; Ctrl-C (operands unchanged, no leftover files).

## Round 16, tester A: structural zeros in products, scalars changing the dtype (2026-12-06, Windows, snapshot 3c3e301)

About 3,000 matmul programs (11 classes x 9 dtypes, views and factors incl. inf / nan, n = 1-1000),
48,300 scalar-op cases (values and dtypes all right), 3,360 inf x inf cases, 2 x 2,576 factor
folds, 2 x 2,128 matrix_power cases, 1,800 element-wise pairs. No crash or hang.

| # | id | Finding | State |
|---|---|---|---|
<!-- rows: round-16-tester-a-structural-zeros -->

## Round 16, tester B: random chains, threads, storage, error paths (2026-12-06, Windows, snapshot 3c3e301)

12,014 random chains of 3-8 operations (every core dtype and class, views, n = 1-2000), 600
linear-algebra programs, 1,000 programs at 1, 2, 4 and 20 threads (integers identical, floats
within rounding), 4,932 save / load / pickle / copy round trips, load racing save and threads
saving to one path (no error, no mixed contents), 8,415 bad-argument expressions. No crash,
hang or wrong value with finite data. Its F1 is 229 (and an overflowing view, fixed with it),
F2 and F5 are 228 (complex infinities), F3 is 232.

| # | id | Finding | State |
|---|---|---|---|
<!-- rows: round-16-tester-b-random-chains -->

## Round 17, tester C: non-finite values and extreme magnitudes on every route, real dtypes (2026-12-06, Windows, snapshot 61d63f7)

About 12,000 random product pairs plus 5,040 structured x structured x dtype pairs with inf / nan,
68,000 element-wise and comparison checks, 1,778 objects x 27 reduction / conversion checks,
1,155 matrix_power objects, 1,500 vector pairs, 11,000 rectangular-identity checks, 889 objects
x 8 read routes. No crash or hang.

| # | id | Finding | State |
|---|---|---|---|
<!-- rows: round-17-tester-c-non-finite -->

## Round 17, tester D: a physicist's workflows end to end (2026-12-06, Windows, snapshot 61d63f7)

No finding. About 40 causal sets (sprinkled d = 2-6 to n = 20,000, density sprinkles, every
synthetic generator, `causet(matrix=)`), every documented method against NumPy / Python on the
export, coordinates against the matrix (0 mismatches), exact integer products and powers to
64 bits, Pauli-Jordan spectra to n = 5000, solve / inv / compute_k to n = 5000, lazy products and
the derived-value cache, save / load / pickle, thread counts 1-20 identical. Two documentation
points, fixed: 2-D index arrays (`np.ix_`) raise TypeError, not listed (Matrix Guide); the
random fill of `causal_matrix(n)` is not transitively closed (its page now says so).


## The Linux wheel (CI, 2026-12-06)

| # | id | Finding | State |
|---|---|---|---|
<!-- rows: the-linux-wheel -->

## Found by the maintainer (2026-12-06, WinDirStat)

| # | id | Finding | State |
|---|---|---|---|
<!-- rows: found-by-the-maintainer -->

## Round 19 (focused, Agent testers with the user docs only, 2026-12-07, Windows, snapshot 9faf7c1)

Tester E: `eigvals_arnoldi` (the block solver two days old). Tester F: out of core on Windows (the
explicit reads). Every finding re-run by the session before acting on it.

| # | id | Finding | State |
|---|---|---|---|
<!-- rows: round-19 -->

## Round 20, tester G: random programs against NumPy (2026-12-07, Windows, snapshot 3c7134e)

~31k random chains of 2-6 operations, ~186k view chains, ~270k element-wise and ~86k matmul
class x dtype x view checks: 5 wrong values (one core cell fixed at once, the rest open).

| # | id | Finding | State |
|---|---|---|---|
<!-- rows: round-20-tester-g-random-programs -->

## Round 20, tester H: a physicist's workflows end to end (2026-12-07, Windows, snapshot 3c7134e)

No wrong value, crash or hang: sprinkling in 2-12 dimensions to n = 150,000 against the
coordinates, order methods, synthetic orders, save / load, exact path counts, the Pauli-Jordan
spectra (2D and 4D, complex64 / complex128, the dense solvers to n = 7,000, `eigvals_arnoldi`
against SciPy's `eigsh` to n = 150,000 out of core), the guides' examples.

| # | id | Finding | State |
|---|---|---|---|
<!-- rows: round-20-tester-h-a-physicist -->

## Round 20, tester I: values at large sizes (2026-12-07, Windows, snapshot 3c7134e)

Dense at 1023 / 4097 / 7919 against NumPy, linear algebra at 2000-4000 by residuals, structured
classes, causal sets to 2 x 10^5 (C @ C to 50,000 by exact identities), out of core (91 results
bit-identical to RAM; a 4D set of 500,000, 15.6 GB, its sums and top-4 Pauli-Jordan values),
vectors past 2^31: one wrong value.

| # | id | Finding | State |
|---|---|---|---|
<!-- rows: round-20-tester-i-values-at -->

## Round 21 (three docs-only Agent testers, 2026-12-07 evening, Windows, snapshot 0e10ffa)

| # | id | Finding | State |
|---|---|---|---|
<!-- rows: round-21 -->

Tester K (a physicist's workflows) found no wrong value: sprinkles in 2-6D to n = 150,000 against
the coordinates (an O(n log n) reference in 2D), path counts, propagator algebra, save / load,
cache freshness after writes, thread-count identity, the Pauli-Jordan spectra (to n = 5,000 dense,
150,000 by `eigvals_arnoldi` against SciPy), out of core, every guide example.
| 293 | L1 | **The machine froze** (RAM and disk at 100%, Windows restarted): the large-size tester's `(2 * C) @ x` at n = 200,000 with int64 values near 2^40. k C x's bound passed 2^53, and the product took the general integer route, which wrote 2 * C out as a dense integer matrix (n = 5,000: 818 MB for a 40 KB result; n = 200,000: ~320 GB). | fixed: the scaled causal matrix's own route (k (C x) over the bits, exact): `test_a_scaled_causal_matrix_times_a_large_integer_vector_stays_on_the_bits`; and a guard for the whole class: a matrix-vector product's own storage is bounded (what its plan declares, twice its operands, or the room, whichever is larger) and past it MemoryError before allocating (core/MemoryPlan.hpp): `test_a_product_refuses_a_temporary_beyond_its_bound_before_allocating_it` |
| 294 | L2 | Integer matrix-vector products whose bound passes 2^53 still write the matrix out dense (`(C + I) @ x`, an eager `2 * C`, a stored int8 matrix, with int64 values near 2^40): 200 MB at n = 5,000. The guard refuses it where it would not fit in memory. | fixed (session 22, Linux): an exact kernel over the stored rows (int64 reads, 128-bit checked sums, the product rule's dtype): `test_integer_matvec_past_2_53_is_exact_without_writing_the_matrix_out` |
<!-- rows: round-21-2 -->

## Session 22 (memory safety, Linux cloud VM, 2026-12-08)

| # | id | finding | state |
|---|---|---|---|
<!-- rows: session-22 -->

## Session 23 (Windows, the maintainer's PC, 2026-12-08; round 38 tester A on 7ca3edd)
| # | Code | What | State |
|---|---|---|---|
<!-- rows: session-23 -->

## The maintainer's own use on a laptop (LINUX_TEST_NOTES.md, 2026-12-08; R1 queue item 12)
| # | Code | What | State |
|---|---|---|---|
<!-- rows: the-maintainer-s-own-use-on -->

## The week's speed and memory hunt (2026-12-15 to 24; the catalog for the pattern review of Tuesday 22 December)
Bror's brief (2026-12-18): find and catalog what halts speed, above all in the memory and
out-of-core system (spills to disk that need not happen, data held in RAM that should not be,
extra passes over files, refusals that come late); fixing is secondary. Every hunt thread adds
its findings here. Area: **ooc** out of core (passes over a file), **ram** data pulled into or
kept in RAM, **spill** writes to disk that need not happen, **refuse** a refusal after the work,
**copy** a whole-operand copy, **kernel** a slow kernel in RAM, **test** the test and CI system.
Cost is measured unless marked "est."; "passes" = bytes read over the operands' bytes, under a
memory limit smaller than the operands (benchmarks/massive.py).
Entries 520-526 (the memory audit) come from benchmarks/residency.py (runs 20261218T184628Z and
20261218T185238Z); how residency is decided today, and the recommendation: design/RESIDENCY_AUDIT.md.

| # | Area | Symptom | Cost | Root cause | Fix |
|---|---|---|---|---|---|
<!-- rows: the-week-s-speed-and-memory -->

Windows check (2026-12-19, r2 at 42a2833f, MSVC 2022 Release): i9-10850K (10 cores), 32 GB RAM,
NVMe, no memory limit (Windows has no cgroup), operands larger than the RAM itself; reads are the
system disk's counters (536). Script `benchmarks/windows_ooc.py`, runs
`20261219T1048*` to `20261219T1116*` (Windows-AMD64-intel-core-i9-10850k-3.60ghz-20c).
The Linux pattern holds; the costs are lower where the operands are only a little past the RAM,
because the standby list keeps the rest:

| Case (Linux entry) | Windows, past the RAM | Linux, under a cgroup limit |
|---|---|---|
| `S @ v`, dense file (468) | n = 72,000 (41.5 GB): 15.2 s, 1.00 pass cold; 0.60 warm | n = 20,000 under 1 GB: 1.03 passes |
| `S @ X`, 4 columns (496) | 347 s, 8.5 passes | n = 12,000 under 1 GB: 6.4 passes |
| `eigvalsh(S, k=4)` (528) | 154 s, 24 single-vector products, 8.2 passes (about 60% of the file stayed cached) | one pass per product |
| `A @ B`, two mapped files (522) | n = 45,000 (2 x 16.2 GB inputs, result in RAM): 946 s, 616 GB read (19 passes); in RAM at 367 GFLOP/s (n = 20,000) about 500 s, so 1.9x | n = 16,000 under 3 GB: 60 passes, 12.9x |
| `save` of a mapped file (533) | 1.52 passes (1.15 for `2 * S`) | 2 passes |
| `load_npy` copy (525) | 28.8 GB: 57.9 s, a 28.8 GB temporary, and 537 | 1.95 GB: 1.96 s, the payload written again |
| `load_npy(mmap_mode="c")` (525) | 0.04 s, but 535 | 2.7 ms |

Windows file handling held up: `pc.save` over a loaded (mapped) file renames under it (the old
object keeps its values, a fresh load sees the new ones), removing a loaded file works, a killed
process leaves no temporary files (they are deleted on open), and `np.save` over a `.npy` that
`load_npy(mmap_mode="c")` maps fails at the writer (`OSError: [Errno 22] Invalid argument`)
instead of ending the reading process as on Linux (load_npy's docstring describes only the
Linux behaviour).


### Round 3 re-test (2026-12-19, r2 at bbb07f4: memory plan steps 1-4 and #199 merged)
Runs 20261219T134828Z (`retest`), 20261219T135221Z (`causal_axis lazy iadd io load_npy`) and
20261219T140832Z (`hunt`) of benchmarks/residency.py, Intel Xeon 2.30 GHz, 4 cores, 15 GB, a
memory cgroup for the limits; n = 12,000 file-backed (1.15 GB) under 1 GiB unless said. Entries
488-502 are in #176 (open) and 535-537 above (#198); their re-test is here.

| # | Now | Measured |
|---|---|---|
| 470 | improved, open | `A + A.T` 5.0 s, 4.0 passes (was over 600 s, 40) |
| 486 | half fixed | dense grid in RAM 2 MB; causal leaves 211 MB; file leaves past the memory 3.5 passes (above) |
| 488 | open | `matrix_power(C, 3) @ v` at 20,000: 66 s, +2.7 GB |
| 489 | open, no file now | `(C.T @ C) @ v` at 20,000: 3.7 s, +2.4 GB in RAM (was 4.6 s, 1.6 GB written) |
| 490 | open on r2 | `C & (C @ C)` at 20,000: 18.4 s; the fix is in #176, not merged |
| 491 | open | `sum(C @ C, axis=1)` at 20,000: 37.6 s |
| 492 | fixed | `diagonal(A @ B)` at 8,000: 0.14 s in RAM (was 5.88), 1.35 s under 1 GB (was 21.6); an element 0.27 s, `[:4]` 1.11 s |
| 493 | fixed (step 7) | `trace(A @ B)` past RAM 24.0 s, one pass, nothing written (r2: 64.4 s, 16.2 GB written) |
| 494 | improved, open | `A.T.copy()` 7.7 s, 4.9 passes (was 91.7 s, 47.8); a 2 x 2 grid's `G.T.copy()` 56 s, 8 passes |
| 496 | improved, open | `A @ X` for 2, 4, 16, 64 columns: 3.1-3.6 s, 3.0-3.4 passes (was 2.2-15.5); step 5 (#200) |
| 497 | open, no file now | `trace(C @ C)` at 100,000: 3.6 s, +1.8 GB in RAM |
| 498 | fixed | `(C + C.T) @ v` at 100,000: 0.056 s against `C @ v` 0.035 s (was 1.6 s) |
| 499 | open | `(C + 2 * C) @ v` at 100,000 under 1 GiB: 10.0 s, 4.8 GB written |
| 500 | fixed (step 4) | `A[:N/2] @ v` 0.29 s, 0.5 passes, nothing written; `A[:, :N/2] @ h` 0.67 s, 1.0 pass |
| 501 | half open | `A[::-1] @ v` 2.3 s, 1.1 GB written (the gather); `(2 * A) @ v` 1.3 s, 1.8 passes against `A @ v` 0.63 s, 1.0 (same kernel, `cpu.matvec.gemv`, route `ram.matvec`) |
| 502, 533 | open | `save` of a file: 2.0 s, 2.0 passes under 1 GiB; 1.95 GB file 3.8 s, 3.9 GB read |
| 485 | stays fixed | `C @ X4` at 10,000: 0.011 s, 5 MB |
| 523 | file gone, open | above |
| 524 | open | `(A+B) @ v`, `sum(A*B)`, `trace(A@B)` at 8,000: +489-493 MB each; `A+B+A` +977 MB; `(A+B) @ v` of files under 1 GiB 1.1 GB written |
| 525 | open (default copies) | `load_npy` 1.34 s, +3.9 GB for 1.95 GB; `mmap_mode="c"` 1 ms |
| 526 | fixed | `A += 1.0` in place: +0 MB, 0.019 s |
| 530 | first write gone | `save(A + B)` 1.31 s, 1.1 GB written (one write) |
| 531 | open | `save_npy` of a 1.95 GB file: +3.9 GB with memory free, refused under 1 GiB |
| 532 | open | `convert_file` 2.9 s free (+3.9 GB); 7.1 s, 3.9 GB written, 21 write-behind passes under 1 GiB |
| 534 | open | `load_npz` (512 MB): +978 MB |
| 528 | not re-run | measured by the memory plan thread after #199 (run 20261219T124554Z) |
| 522 | not re-run | step 5 (#200) |

Round 3's patterns (for Tuesday's review). The plan's two root causes are shrinking where steps
1-4 reached (470, 493, 494, 496 went from 40-48 passes to 4-9; 500, 498 fixed). The new entries
fit neither: (a) **copy-on-write at the granularity of a whole storage** (538): one element
written beside any view copies the matrix; (b) **a cheap representation lost to a consumer that
does not know it** (541, with 488, 491, 492, 497, 523): the bits, a whole product or an n^3
integer temporary are built for answers the points, the order layer or the structure give; and
(c) **entries the shared layer does not cover yet** (539 no plan, 540 a closure excluded from the
panel route, 486 a grid's leaves outside the panel product): each is one missing case in a
shared mechanism, not a mechanism missing.


### Past the RAM for real (2026-12-19, no cgroup)
Bror asked for tests at really large sizes, with data past the RAM and not only under caps. A
17 GB float64 matrix (n = 46,000) as `.pycauset` on this 15 GB machine, opened by r2 (ab5557e)
and by 84da1db (r2 before memory plan step 1) in the same session, on the same file, caches
dropped before each measurement. The file cannot be opened at all with Linux's default
overcommit (543), so these runs set `vm.overcommit_memory = 1` (runs 20261219T160141Z, new, and
20261219T160516Z, old: its `commit_info` is the tree that ran the script, ab5557e; the build it
measured was 84da1db, named in its profile, and `--python` runs now record `measured_commit`).
Run 20261219T155939Z records the refusals of 543 (the `.npy` mapping, default overcommit).

| Operation | r2 now | before the memory plan |
|---|---|---|
| `A @ v` | 8.8 s, 1.0 pass | 8.7 s, 1.0 pass |
| `A.T @ v` | 10.4 s, 1.0 | 13.0 s, 1.0 |
| `sum(A)`, `sum(A, axis=0)`, `sum(A.T, axis=0)` | 9.0-10.4 s, 1.0 | 10.0-10.5 s, 1.0 |
| `A @ X4` | 15.1 s, 1.4 passes | 15.0 s, 1.4 |
| `A + 1` | 24.1 s, 1 pass, 16 GB written | 23.7 s, the same |
| `A + A.T` | 25.9 s, 1.7 passes, nothing written | 34.7 s, 1.6 passes, 8 GB written |
| `A.T.copy()` | 50.0 s, 2.1 passes | 45.7 s, 2.1 |
| `save(A)` | 32.7 s, 2.0 passes (502 / 533) | 30.5 s, 2.0 |

What this corrects: at 1.13x the RAM the two builds are the same within the disk's noise, except
`A + A.T` (25% faster, no write). The large factors of the re-test above (470: over 600 s to 5 s;
494: 92 s to 7.7 s; 496) were measured inside a 1 GiB cgroup with a 1.15 GB file, and their "before"
figures come from other threads' runs on other days and machines; a cgroup limit holds the page
cache of the operands far tighter than real memory pressure does, so those factors describe the
cgroup case, not a machine whose RAM the data exceeds. Here, with 13.5 GB of the 17 GB file in the
page cache, the strided reads that cost 40 passes under the cap cost 1.6-2.1. The pass counts of
each run are exact (the process's read counter); the cross-run "before" factors are not
like-for-like and should not be quoted as speedups. Data many times the RAM is not measured yet
(the disk holds two 17 GB files at most here).


### Past the RAM at 3.3x (2026-12-19 evening: a balloon, no cgroup; and Bror's PC)
A 10 GiB balloon (`residency.py --balloon 10`: another process holds 10 GiB of written memory;
no swap, so it cannot be paged out) leaves about 5.2 GB of this 15 GB machine for the run and its
page cache: the 17 GB matrix (n = 46,000, random values) is 3.3x what is left, its 8.5 GB packed
`A + A.T` 1.6x, the 7.2 GB n = 30,000 operand of `A @ A` 1.4x (2.8x with its result). The 60 GB
disk allowance held no larger file beside a result and the 10 GiB disk reserve. r2 (#207 in;
`.so` built at db6a812) against 84da1db (before the memory plan), same session, same files,
caches dropped before each measurement, `vm.overcommit_memory = 1` for the old build (543: with
the default it refuses the file, run 20261219T181057Z; r2 opens it since #206). Runs:
20261219T181059Z (new), 20261219T201412Z, 20261219T202440Z, 20261219T205044Z (old),
20261219T204444Z (new `A @ A`), 20261219T214559Z (new with 496's fix). "Passes" are the
process's read bytes over the file size.

| Operation | r2 | before the memory plan |
|---|---|---|
| `A @ v`, `A.T @ v`, `sum(A)`, `sum(A, axis=0)`, `sum(A.T, axis=0)` | 8.8-11.8 s, 1 pass | 8.6-12.8 s, 1 pass |
| `A @ X4` | 507 s, 40 passes (643 GB) | 514 s, 40 passes |
| `A @ X4`, 496's fix (this PR) | **10.8 s, 1 pass, +112 MB** | |
| `A + 1` | 22.4 s, 1 pass, 16 GB written | 21.5 s, the same |
| `A + A.T` | over 1500 s (stopped): 1.30 TB read, 0.3 GB of the 8.5 GB result written | over 600 s: 0.52 TB, the same read rate |
| `A.T.copy()` | over 1500 s: 1.26 TB read | over 600 s: 0.50 TB, the same rate |
| `save(A)` | 30.3 s, 2 passes (533) | 31.2 s, 2 passes |
| `eigvalsh(S, k=4)`, S packed 8.5 GB | 1190 s, 1.67 TB read (197 passes) | over 1500 s: 2.29 TB read |
| `A @ A`, n = 30,000 | **354 s**, 82 GB read, 16.6 GB written | **1303 s**, 573 GB read, 275 GB written |

What it says about the memory revamp at real scale: where a route reads the file once (the
products by panels, the reductions, `A + 1`), both builds run at the disk's speed and are the same;
the revamp pays where it changed the route: the tiled GEMM (522) is 3.7x faster with 7x less read
and 17x less written, and the block eigensolver (528) at least 1.26x. It does not pay where the
route reads a transposed operand: 470 and 494, "improved" to 4-5 passes inside a 1 GiB cgroup and
to 1.6-2.1 passes at 1.13x the RAM, read 75+ passes in 25 minutes here and are unusable (est. 10 h
for `A + A.T`), in both builds. The cgroup and the 1.13x runs hid it: what decides is the ratio of
the data to the memory that is really left.

Bror's PC (Windows, 34 GB RAM, i9-10850K; runs 20261219T201832Z ... 20261219T205534Z, branch of
the Windows port): the disk held a 23.3 GB matrix (n = 54,000), 0.68x the RAM, so these are not
past-RAM figures. The old build cannot open it at all (535's twin: the copy-on-write view charges
21.7 GiB to the commit limit; under the guard's commit cap "Failed to map view of file"). r2 runs
every case (`A @ v` 10 s, `A @ X4` 115 s and 5.6 passes, `A + A.T` 78 s, `A.T.copy()` 165 s);
`eigvalsh(S, k=4)` takes 348 s against the old build's 173 s with the same bytes read (544).

| # | Kind | Symptom | Measured | Cause | Status |
|---|---|---|---|---|---|
| 496 | ooc | (above) thin `A @ X` of a file past the memory | 3.3x past RAM: 507 s, 40 passes for 4 columns | one `?gemm` over the whole mapping; `gemm_grid` panels only from 2 x 10^10 flops | fixed (this PR): op(B) of at most 64 columns (`ooc::thin_product`) is the panel product on every route (`ooc::panel_gemm`, shared with the eigensolver's block product and `dense_gemv`): 10.8 s, 1 pass. In RAM the same or faster (n = 20,000, 16 columns 0.91 s against 1.41 s on 84da1db; runs 20261219T214630Z, 20261219T214714Z). `test_a_thin_product_reads_a_by_panels_with_the_same_bits_in_ram_and_in_a_file` |
| 470, 494 | ooc | re-opened at scale: an element-wise op or a copy reading a transposed dense file | 3.3x past RAM: over 1500 s and 1.3 TB read for `A + A.T` and `A.T.copy()` (above), the old build the same | the transposed operand is read one result row (one stored column) per task: 8 bytes of each 4 KB page, with read-around, so the pages a column needs are evicted before the next 511 columns use them | fixed (memory plan step 6, #212: mirror tiles, 512 x 512 blocks of the transpose read as one 4 KB run per stored row, a band of rows at a time, read-around on). Same session, same file, 3.3x: `A + A.T` 39.2 s and 22.8 GB read against over 600 s and 526 GB on r2 before #212 (47e7963); `A.T.copy()` 50.5 s and 18.4 GB against over 600 s and 515 GB (runs 20261219T221351Z, 221435Z against 221840Z, 222842Z) |
| 501 | (3.3x) | `(2 * A) @ v` of the 17 GB file reads it twice: 20.1 s, 32.3 GB; `A[::2, ::2] @ v` gathers 4 GB to a file first, 19.3 s; `sum(A * A)` writes the product, 35.4 s, 16 GB written (524) | run 20261220T123518Z | the scaled view's range check (`view_leaves_range`: the stored magnitudes, one pass) before the product | `(2 * A) @ v` fixed (PR 249: the range measured on the product's own read; 11.9 s, one pass); the gather and `sum(A * A)` open |
<!-- rows: hunt -->

### The scorecard at planner v1 (2026-12-22, 01:48-03:00 UTC; cloud)
`residency.py --cases scorecard`, `--balloon 10` (5.6 GB left of 15 GB, no swap), `--guard-each 1024`,
`--timeout 600`, caches dropped before each measurement, `vm.overcommit_memory = 1`; r2 at dc4318a
(planner steps 1, 3 and 4 part 1: PRs 331, 336, 342, 343) against af0fdf8 (the commit before PR 331),
same session, same files (the 17 GB n = 46,000 matrix, its 8.5 GB packed A + A.T, the 7.2 GB
n = 30,000 matrix), the new build first. Runs 20261222T014806Z (dc4318a), 20261222T021251Z (af0fdf8,
named by the tree that ran the script: `measured_commit` in its profile), 20261222T021242Z /
023633Z (row 12 without the balloon). "Read" is the process's read bytes; the file is 16.1 GB.

| Row | Operation | dc4318a | af0fdf8 | State |
|---|---|---|---|---|
| 1 | `A @ v` | 33.3 s (the run's first measurement; 16.1 GB read) | 11.2 s, the same read | green (one pass; the 33 s was a one-off: 12.3 s when rerun, below) |
| 1 | `A.T @ v`, `sum(A)`, `sum(A, axis=0)`, `sum(A.T, axis=0)` | 14.0 / 9.3 / 9.5 / 11.0 s, 16.1-16.2 GB read | 12.4 / 8.6 / 8.9 / 8.6 s, the same | green (one pass, disk speed; 5-25% slower in this run) |
| 1 | `A + 1` | 24.5 s, 16.2 GB read, 16.1 GB written | 23.9 s, the same | green |
| 2 | `A @ X4` / `A @ X64` | 12.3 / 13.9 s, one pass | 10.9 / 12.9 s | green |
| 3 | `A @ A`, n = 30,000 | 478 s, 83.9 GB read, 22.0 GB written | 451 s, 83.9 GB read, 21.4 GB written | green (the same on both; the 318 s of 2026-12-20 was another machine: below) |
| 4 | `A + A.T` | 36.0 s, 16.3 GB read | 32.0 s, 16.8 GB read | green |
| 4 | `A.T.copy()` | **40.2 s, 16.3 GB read** | 44.3 s, 19.3 GB read | green (1.01 passes, was 1.20) |
| 4 | symmetry check (random A) | 0.13 s | 0.11 s | green |
| 5 | `eigvalsh(S, k=4)`, packed 8.5 GB | over 600 s, 487 GB read | over 600 s, 524 GB read | open (528: the spectrum's passes) |
| 6 | `trace(A @ A)` | 20.5 s, 16.3 GB read, nothing written | 23.6 s, the same | green (one pass) |
| 7 | `save(A)` / `save_npy(A)` | 24.8 / 29.0 s, one pass each | 27.0 / 25.2 s | green |
| 8 | `A += 1` | 29.3 s, 16.2 GB read, 16.1 GB written | 25.1 s, the same | green on a computed operand (the loaded-file case past the RAM is the PC's: a new copy last seen there) |
| 9 | `(A + A) @ v` | 37.8 s, 16.2 GB read, nothing written | 43.2 s, the same | green (one pass) |
| 9 | `sum(C, axis=1)`, n = 150,000 causal / `(C + 2C) @ v`, n = 100,000 | 0.10 / 0.09 s, nothing written | 0.15 / 0.16 s | green (`(C + 2C) @ v` checked against NumPy at n = 20,000) |
| 11 | `det`, `solve`, `inv` of the 17 GB A; `eigvals_skew(PJ, 4)`, n = 50,000 | refused in 2-14 ms | refused in 2-18 ms | green |
| 12 | `A @ B` in RAM, n = 8,000 (no balloon) | 4.85 s | 5.42 s | green against this old build (3.68-3.91 s in the 2026-12-20 run, another session) |

What the planner changed on these rows: `A.T.copy()` (19.3 -> 16.3 GB read, 9% faster). The other rows
read dense storage in stored order already, and are the same within this machine's run-to-run spread
(one measurement each; the differences of 5-25% on rows 1 and 8 go both ways across the table and
need a repeat before either build is called faster). The planner's effect is on structured and
transposed operands, which the read gate measures: 5,119 -> 1,602 cells over 2.5 reads (36,547
measured, rerun independently on dc4318a: the PR's number exactly). Row 10 and the Windows column
wait for the PC.

**Row 3's 318 s and row 1's 33 s, settled (03:09-03:26 UTC, same session).** The first scorecard's
`A @ A` (318 s at bd15ccd) was measured on a Xeon at 2.30 GHz; this machine is a Xeon at 2.10 GHz.
bd15ccd built here and run on the same files, then r2 at 59464ce (dc4318a with PR 344):

| Operation | bd15ccd (2026-12-20's build) | r2 59464ce |
|---|---|---|
| `A @ A`, n = 30,000 | 473.5 s, 84.0 GB read, 21.9 GB written | 442.1 s, 83.6 GB read, 20.1 GB written |
| `A @ v` | 11.6 s (11.1 s in a second run) | 12.3 s |
| `A.T @ v` | 14.9 s | 14.3 s |

So no merge since 2026-12-20 slowed the product: the same build is 1.5x slower on this machine
(and writes 21.9 GB here where it wrote 15.7 GB there, presumably the write-behind's passes following the
machine's pace: not looked into). Cloud numbers compare only within one session. Runs 20261222T030935Z (bd15ccd),
031802Z (59464ce), 032559Z (bd15ccd, `A @ v` only: the second round was stopped).

### The scorecard, first cloud run (2026-12-20, 00:00-00:50 UTC)
`residency.py --cases scorecard` (rows of documentation/dev/FINISH_R2_WEEK.md), `--balloon 10` (about
5.0 GB left of 15 GB, no swap), `--guard-each 1024`, `--timeout 600`, caches dropped before each
measurement; r2 at bd15ccd (#215 in) against 84da1db (before the memory plan; `vm.overcommit_memory
= 1`, 543), same session, same files: the 17 GB n = 46,000 matrix (3.3x), its 8.5 GB packed A + A.T
(1.6x), a 7.2 GB n = 30,000 matrix for row 3. Runs 20261219T232613Z (r2), 20261219T234225Z (old),
20261220T003417Z / 003940Z (row 3), 20261220T004941Z / 004947Z (row 12 without the balloon).
"Read" is the process's read bytes; the file is 16.1 GB (row 3: 7.2 GB; row 5: 8.5 GB).

| Row | Operation | r2 | 84da1db | State |
|---|---|---|---|---|
| 1 | `A @ v`, `A.T @ v`, `sum(A)`, `sum(A, axis=0)`, `sum(A.T, axis=0)` | 8.2-11.3 s, 16.1 GB read | 8.1-12.0 s, the same | green (disk speed, one pass) |
| 1 | `A + 1` | 22.0 s, 16.1 GB read and written | 21.9 s, the same | green |
| 2 | `A @ X4` / `A @ X64` | **9.4 s** / 11.0 s, one pass | **456 s** (643 GB read) / 12.2 s | green (#215) |
| 3 | `A @ A`, n = 30,000 | **318 s**, 82 GB read, 15.7 GB written | over 600 s: 286 GB read, 133 GB written | green (step 5) |
| 4 | `A + A.T` / `A.T.copy()` | **36.3 s** (23 GB read) / **49.0 s** (17.9 GB) | over 600 s (548 GB) / over 600 s (535 GB) | green (#212) |
| 4 | symmetry check (random A) | 0.10 s | 0.07 s | green (the first mismatch ends it: not a pass test) |
| 5 | `eigvalsh(S, k=4)`, packed 8.5 GB | over 600 s: 936 GB read (alone: 1128 s, 1.68 TB, run 20261219T223930Z) | over 600 s: 962 GB read | open (528: ~197 passes, the spectrum's; 16-wide blocks 690 s, handed to Lane A: "Rows 5 and 12 explained") |
| 6 | `trace(A @ A)` | **43.5 s**, 31 GB read, 8.5 GB written; after step 7 (#218) 65.2 s, 12.2 GB written (550) | over 600 s, 549 GB read | improved (#212's tiles in `A * A.T`); open: 550 |
| 7 | `save(A)` | 29.2 s, 32 GB read (2 passes, 533) | 28.0 s, the same | open (step 8) |
| 7 | `save_npy(A)` | refused (export to NumPy, 531) | refused | open (step 8) |
| 8 | `A += 1` | 22.4 s, a new 16 GB result | 22.6 s, the same | open (step 9) |
| 9 | `(A + A) @ v` | 32.4 s, 32 GB read, 16 GB written (524) | 35.5 s, the same | open (step 10) |
| 9 | `sum(C, axis=1)`, n = 150,000 causal | 1.24 s, nothing written | 2.93 s, 1.3 GB written | improved (523: the bits remain) |
| 9 | `(C + 2C) @ v`, n = 100,000 | 9.6 s, 4.8 GB written (499) | 9.4 s, the same | open (step 10) |
| 11 | `det`, `solve`, `inv` of the 17 GB A | refused in 1-2 ms | refused in 1-2 ms | green (471) |
| 11 | `eigvals_skew(PJ, 4)`, n = 50,000 | refused after 6.3 s (the skew check first) | grew to 14 GB, killed by the OOM killer (549) | improved: refuses; 539's "before the check" open |
| 12 | `A @ B` in RAM, n = 8,000 (no balloon) | 3.91 s | 3.68 s (6% faster) | open: the product's 124-call grid costs 26% against one call ("Rows 5 and 12 explained"; handed to Lane A); with the balloon the budget's rising rule puts the result in a file (548, by design) |

Rows 10 (write-behind on the budget; Windows) and the PC column are not in this run: the PC was off.

### The scorecard on the PC, rows 1-5 (2026-12-20, 11:45-15:00 UTC; Lane B item B3)
The maintainer's PC (i9-10850K, 10 cores, 34 GB RAM, NVMe at about 2.7 GB/s), no cgroup, each
measurement under a guard of its own (`--guard-each 2048`), below-normal priority, the largest
other file of the directory read before each measurement (Windows has no drop_caches; at 0.68x the
RAM that leaves a varying part of the file cached, so row 1's device reads differ run to run): the
23.3 GB n = 54,000 matrix `a54k` (0.68x the RAM) and its 11.7 GB packed A + A.T `s54k`. r2 at
7e713a2, the same with PR 250 (5ed74ee, the fix below), and 84da1db (before the memory plan),
same session, same files; "read" is the device's (machine-wide; psutil misses mapped reads on
Windows). Runs 20261220T114729Z, 115620Z, 115958Z, 120829Z (r2), 123202Z (84da1db), 133240Z,
134006Z, 134630Z, 135634Z (row 5 on the way to the fix), 144148Z (PR 250).

| Row | Operation | r2 7e713a2 | PR 250 | 84da1db | State |
|---|---|---|---|---|---|
| 1 | `A @ v` / `A.T @ v` | 10.8 / 9.8 s | 9.6 / 10.9 s | 9.0 / 8.9 s | same disk rate (1.6-2.3 GB/s); a clean old-vs-new needs the past-RAM size |
| 1 | `sum(A)` / `sum(A, axis=0)` / `sum(A.T, axis=0)` | 11.1 / 7.9 / 7.9 s | 10.1 / 9.6 / 10.1 s (14 GB read) | 14.1 / 6.7 / 6.9 s (9.4 GB read) | as above |
| 1 | `A + 1` | 62.5 s | 54.6 s | 54.9 s | same |
| 2 | `A @ X4` / `A @ X64` | **11.2 / 12.5 s**, 22 GB read | 9.8 / 11.2 s | 189 s (173 GB) / 92.8 s (111 GB) | green (#215) |
| 3 | `A @ A`, n = 54,000 (operand and result 47 GB together) | 939 s, 160 GB read | 1,005 s, 109 GB read | not measured (its runs hang on this PC: 559; the cloud's n = 30,000 took over 600 s) | as r2 |
| 4 | `A + A.T` | **149 s**, 118 GB read | 152 s | stopped by hand at 34 min: idle (no CPU, no disk) after 464 CPU-s; its 1,500 s timeout did not fire (567) | green |
| 4 | `A.T.copy()` / symmetry check | 79.2 s, 21 GB read / 0.43 s | 84.0 s / 0.43 s | stopped by hand at 32 min (reading at 0.2 GB/s, 697 CPU-s; 559) / idle after 15 CPU-s for 10 min, stopped by hand | green |
| 5 | `eigvalsh(S, k=4)`, 16-wide (the default from 8 GB stored) / 4-wide | 501 s / 478 s, the file read once | **82.7 s / 95.2 s** | 170 s | green with PR 250 |

**Row 5's three causes (all on Windows, the file in memory).** (a) `budget::keep_resident` counted
the write-behind's resident part of the file (10.9 GB, held in the ledger as `Held::resident`)
against keeping that same file, and `resident_bytes` was 0 on Windows: with 24 GB free each pass
let the file go past its resident part and faulted it back (`A @ v` of `s54k` 2.4 s against 0.29
s). (b) `ooc::for_each_panel` asked for a read-ahead of the whole file at every pass:
PrefetchVirtualMemory checks every page, 0.42 s for a resident 11.7 GB. (c) The w-wide packed
product streamed X and the scatter buffer (n x w each, 6.9 MB at w = 16) once per 4-row group: a
16-wide product took 2.35 s. Fixed: the range's own resident part is given back and
`resident_bytes` is its working-set pages (QueryWorkingSetEx, sampled), also for the write-behind's
"still to come"; no read-ahead of a resident single panel; the wide product a tile of 8192 / w
columns at a time for all of a chunk's groups. `A @ v` 0.31 s, a 4-wide product 0.32 s, a 16-wide
one 0.49 s (`_matrix_block_multiply`, n = 54,000). The tiles are a function of n and w only (the
sums still do not depend on the panels).

### The scorecard on the PC past the RAM, rows 1, 2, 4 (2026-12-20, 16:46-17:05 UTC; Lane B item B3)
The PC as above, a 51.2 GB n = 80,000 matrix `a80k` (random values, 1.5x the 34 GB RAM), the
same harness and guard (`residency.py --n 80000 --cases scorecard --only ...`, `--guard-each
2048`, below-normal priority). r2 with PR 250 (27f6aabc's build, the package of 1dc99dc) against
84da1db, same session, same file. Runs 20261220T164612Z (r2), 20261220T170443Z (84da1db).
"Read" is the device's (machine-wide).

| Row | Operation | r2 (PR 250) | 84da1db | State |
|---|---|---|---|---|
| 1 | `A @ v` / `A.T @ v` | 21.4 / 21.7 s, 48.8 GB read (2.3 GB/s) | refused: "Failed to map view of file" (535: the copy-on-write view's commit charge) | green (one pass at disk speed) |
| 1 | `sum(A)` / `sum(A, axis=0)` / `sum(A.T, axis=0)` | 30.2 / 32.0 / 33.6 s, 48.9 GB read | refused (535) | green (one pass) |
| 1 | `A + 1` | 143 s, 83 GB read, the 51 GB result | refused (535) | runs; slow write (580) |
| 2 | `A @ X4` / `A @ X64` | 22.3 / 27.6 s, 48.8 GB read | refused (535) | green (one pass) |
| 4 | `A + A.T` | 368 s, 368 GB read | refused (535) | runs; seven passes (568) |
| 4 | `A.T.copy()` / symmetry check | 208 s, 69 GB read / 0.44 s | refused (535) | runs; slow write (580) / green |

The old build cannot open a file past the RAM on Windows at all, so every row is new against
nothing; against the goal, the reads of rows 1 and 2 are one pass at the disk's speed, and the
two rows that write a 51 GB result or read a transposed term are not (568, 580).

**Rows 7, 10 and 12 on the PC (17:08-17:16 UTC).** Runs 20261220T170805Z (r2, a80k),
20261220T171113Z (r2, a54k), 20261220T171336Z (84da1db, a54k); "wrote" is the process's.

| Row | Operation | r2, 51 GB (1.5x) | r2, 23 GB (0.68x) | 84da1db, 23 GB | State |
|---|---|---|---|---|---|
| 7 | `save(A)` | 62.6 s, 48.8 GB written, 48.9 GB read | **28.2 s**, 22.2 GB written, 22.3 GB read | 70.9 s, 22.2 GB written, 27.4 GB read | green (one pass) |
| 7 | `save_npy(A)` | 63.8 s, 48.8 GB written | **29.5 s**, one pass | refused: NumPy could not allocate 21.7 GiB | green (streamed) |
| 10 | the deleted results' disk space | all back within two minutes of the last run (323.1 GiB free, the expected value with the three files left) | | | 545 not seen in these runs |
| 12 | `A @ B`, n = 8,000, in RAM | 2.04 s | 2.06 s | 2.54 s | green |

**Rows 6, 8, 9 and 11 on the PC (17:16-18:00 UTC), the 23 GB file.** Run 20261220T171642Z (r2).
84da1db's run hung on its first measurement (`A += 1` idle after 505 CPU-s, 567) and was stopped
by hand, so it has no numbers here.

| Row | Operation | r2 | State |
|---|---|---|---|
| 6 | `trace(A @ A)` | 21.9 s, 22.3 GB read (one pass) | green on the PC |
| 8 | `A += 1` | 57.1 s, 36.8 GB read | runs; as `A + 1` (580) |
| 9 | `(A + A) @ v` / `sum(C, axis=1)`, 150k / `(C + 2C) @ v`, 100k | 16.7 s, one pass / 0.05 s / 0.06 s | green on the PC |
| 11 | `det`, `solve`, `inv`, `eigvals_skew(PJ, 4)` | refused in under 10 ms each | green on the PC |

**568 and 580 probed for Lane A (17:20-18:10 UTC).** A mapped file sized with SetEndOfFile and
written out of order by 8 threads reads nothing back and writes at 1.0-1.16 GB/s (16 GB; only a
sparse file reads its 16 GB back), so the file's valid data length is not the cause. Of the 23 GB
file (fresh process, the 51 GB file read first): `A + A.T` 124.6-129.9 s, 124.6-130.3 GB read,
29.8-30.6 GB written for an 11.7 GB packed result; `A + 1` 52.7-53.7 s, 38.4-38.5 GB read,
40.1-40.8 GB written for a 23.3 GB result; the same with the resident part off
(`_set_io_hints(True, True, False)`), and no page-file use (0.12 GB throughout). Both results are
files: each is written 1.7-2.5 times.

**580's cause, outside PyCauset (18:15-18:50 UTC).** 40 GB written into a new file (past the RAM),
64 MB at a time, then flushed: through a mapping of the SetEndOfFile-sized file 54.6-75.4 s
(0.53-0.73 GB/s) with 15-40 GB read, whatever the order (one writer front to back, eight writers in
blocks), the write-behind's flushing on or off, each chunk flushed and released by its writer, or
a sparse file (which reads every page even at 8 GB, in RAM); buffered WriteFile into the sized
file 88.1 s and 80.3 GB written (twice); buffered WriteFile growing the file 34.6 s, 40 GB, nothing
read; unbuffered WriteFile (FILE_FLAG_NO_BUFFERING | WRITE_THROUGH) into the sized file **28.9 s
(1.38 GB/s), 40 GB written once, nothing read**. At 8-16 GB (in RAM) the mapped writes read
nothing. So on Windows a result written through its mapping past the memory costs 0.75-1 extra
pass of I/O (read back or written twice: `A.T.copy()` of the 23 GB file 69.5 s, 27 GB read, 40.7 GB
written) and runs at about half the disk's write speed; the write-behind, the resident part and
the read-ahead hints do not change it. Rule broken: write once, at disk speed. The fix this points
to is explicit writes, the mirror of the explicit reads (RangeReader): a result past the memory
written from the kernels' tile buffers with unbuffered writes at its offsets, never through the
mapping's pages, chosen once per call by the shared layer. Probes: `win_write_probe2.py`,
`wf_probe.py`, `wf_direct.py` (the project folder).

**568: the same transposed operand, two families.** Same protocol: `A.T.copy()` (map family,
`convert.map`, mirror tiles) reads 27 GB (1.16 passes); `A + A.T` (`zip.add`, the square route of
mirror tiles, a packed symmetric result) reads 123-130 GB (5.3 passes), with the read-ahead hints
off too (123 GB). The extra reads are the zip family's square route's, not the mirror tiles' own.

### Rows 5 and 12 explained (2026-12-20, 01:20-02:40 UTC; Lane B item B4)
Same cloud machine class as the scorecard (4 cores, 15 GB), r2 at a37dbcf; runs
20261220T012122Z (row 5 at real scale, `residency.py --cases eig_width`, `--balloon 10`,
`--guard-each 1024`), 20261220T015726Z and 015732Z (in-RAM probes; a counter of the block
passes and the product's grid from environment variables were patched into a probe build and
taken out again).

**Row 5 (528): the passes are the spectrum's, the block width is the lever.** `S = A + A.T` of a
uniform [0, 1) matrix has one outlier (about n) and the rest on a semicircle with edges at about ±0.82 √n (entry
variance 1/6), so the next three wanted values sit at both edges a few hundredths apart (n = 16,000: -103.095, -103.073,
103.188), relative gaps near 2e-4, which any Krylov method pays for. In RAM the block solver's
passes grow slowly with n and stay below ARPACK's single products at the same tolerance (1e-6):

| n | PyCauset passes, w = 4, m = 64 (default) | w = 8, m = 128 | w = 16, m = 256 | ARPACK products (ncv 20 / 64 / 128) |
|---|---|---|---|---|
| 4,000 | 103 | 74 | 56 | 278 / 182 / 251 |
| 8,000 | 121 | 85 | 68 | 313 / 241 / 252 |
| 16,000 | 146 | 108 | 87 | 313 / 298 / 373 |
| 46,000 (row 5, past the RAM) | ~197 (1,128 s, 1.68 TB read) | ~142 (**910 s**, 1.21 TB) | ~97 (**690 s**, 826 GB) | |

Past the RAM a pass is the file read: 5.7 s at w = 4, 6.4 s at 8, 7.1 s at 16, so the 16-wide
pass with a 256 basis (188 MB at n = 46,000) is 1.63x faster overall. In RAM the wider block is
slower (n = 16,000: 21.2 s against 7.9 s; the work per pass grows, the pass costs nothing to
read), and the values depend on the width to rounding, which is why it is one setting today
(MatVec.cpp `matrix_block_width`: "the values must not depend on the machine"). The fix handed
to Lane A (A6): choose the width and the basis from the matrix's own facts, the same on every
machine (for example a stored class past a size, or the plan's route when the operand cannot be
held), w = 16, m = 256 where a pass is a read. No pass is wasted beyond that: the block solver
already reads less than ARPACK would.

**Row 12: the product's block grid, not the panel height.** `A @ B` at n = 8,000 in RAM, five
runs each, two sessions (s, min to max):

| `gemm_grid` (TiledGemm.hpp) | calls | time |
|---|---|---|
| r2: a panel per 2e10 flops (31 panels of 259 rows), 2,048-column blocks | 124 | 3.88-4.25 |
| the same panels, whole rows | 31 | 3.66-3.83 |
| a panel per 2e11 flops, 2,048-column blocks | 20 | 3.32-3.55 |
| a panel per 1e11 flops, whole rows | 10 | 3.25-3.31 |
| a panel per 2e11 flops, whole rows | 5 | 3.21-3.29 |
| one call (no grid) | 1 | 3.09-3.27 |
| NumPy | 1 | 3.09-3.11 |

Each call repacks its operands and starts OpenBLAS's threads on a short panel: 124 calls cost
26% over one call on this machine (the 6% of the scorecard was against the old build on another
session). The grid is a function of the shape only, so the in-RAM and tiled routes give the same
bits; a coarser grid changes only products below 64 panels' worth (about 1.3e13 flops at 2e11 a
panel, n up to ~18,000 square), which run in RAM anyway. The fix handed to Lane A (A6): a panel
per ~2e11 flops (about 0.6 s a call here, still fine for Ctrl-C and progress) and whole rows
where the panel fits, the 2,048-column blocks only where the tiled route holds strips; measure
it against one call on the PC too (20 cores: more threads per short call).

**548 explained**: see the entry: the balloon leaves less than twice the reserve, so the budget's
rising rule places even the inputs in files. Row 12 is measured without it.

### PRs 220 and 222 before they merge: rows 6, 7 and 8 at 3.3x (2026-12-20, 02:07-02:12 UTC; Lane B item B5)
Same session, same 17 GB file, `--balloon 10`, `--guard-each 1024`; r2 at a37dbcf against PR 222's
head bb365cb (steps 8 and 9 and the 550 fix; it contains PR 220); runs 20261220T020752Z (r2) and 020928Z (PR 222).

| Row | Operation | PR 222 | r2 (a37dbcf) | State |
|---|---|---|---|---|
| 6 | `trace(A @ A)` | **17.6 s**, 19.7 GB read (1.2 passes), nothing written | 66.9 s, 47.5 GB read, 12.5 GB written, 251 write-behind passes | green once merged (550 fixed; bd15ccd took 43.5 s) |
| 7 | `save(A)` | **16.2 s**, 16.2 GB read (one pass) | 31.0 s, 32.3 GB read (533's checksum pass) | green once 220 / 222 merge (runs 20261220T021124Z / 021047Z) |
| 7 | `save_npy(A)` | **16.0 s**, one pass | refused (export to NumPy, 531) | green once they merge |
| 8 | `A += 1` of a loaded file | 23.8 s, 16.1 GB read and written | 22.1 s, the same | open: a loaded file still gets a new storage (PR 222: its written pages would be private memory); the in-RAM and computed cases are PR 222's own table |

### PR 224 before it merges: rows 5 and 12 (2026-12-20, 05:14-05:46 UTC; Lane B item B5)
Same session, r2 at f1a512f against PR 224's head 76f711a (A6's fixes: a 16-wide eigensolver block
for a stored class of 8 GB or more, and a `gemm_grid` panel per 2e11 flops), both run by PR 224's
`residency.py` (`--python` per build).

| Row | Operation | PR 224 | r2 (f1a512f) | State |
|---|---|---|---|---|
| 5 | `eigvalsh(S, k=4)`, 8.5 GB packed (n = 46,000), `--balloon 10` (1.6x) | **661 s**, 751 GB read | 1,137 s, 1.69 TB read | better (1.7x the speed, 2.2x fewer bytes): matches PR 224's 675 s; 751 GB is ~89 passes over the file (r2: ~200), so it stays open against the PC's in-RAM time (B3) |
| 12 | `A @ B`, n = 8,000 in RAM, no balloon, 5 runs alternating | **3.37-3.52 s** (min 3.37) | 3.87-4.28 s (min 3.87) | better (13%): one BLAS call took 3.1 s ("Rows 5 and 12 explained"; NumPy 3.1 s), so PR 224 is within ~9% of it |

Runs: row 12 20261220T051425Z-051509Z (r2 at :25, :35, :44, :54, :04; PR 224 the others, profiles
`row12-r2` / `row12-224`); row 5 20261220T051543Z (PR 224) and 20261220T052647Z (r2).
For the PC (B3): PR 224 picks the 16-wide block from the matrix's stored size alone. An 8.5 GB
packed matrix that is held in RAM (64 GB) does about 4x the work per pass, and PR 224 measured
60 s against 29 s for this at n = 30,000. Row 5 on the PC runs at both widths.

### PR 250's tiled wide packed product in RAM on Linux (2026-12-20, 17:07-17:11 UTC; Lane B item, by Lane A)
The cloud (4 cores, 15 GB), no balloon: `eigvalsh(S, k=4)` of the file-backed symmetric n = 30,000
(3.6 GB packed, resident), the eigensolver's block width set by `_set_eigen_block_width`; r2 before
PR 250 (its worktree at 16:10 UTC) against r2 with it plus PR 256, both by `residency.py --cases
eig_below_ram` (runs 20261220T170739Z old, 170926Z new).

| Width | before PR 250 | with PR 250 | State |
|---|---|---|---|
| 4 | 36.5 s (35.0 s in a second run) | 40.6 s (36.4 s) | the same within noise |
| 16 | 70.0 s (61.9 s) | 63.7 s (59.6 s) | ~5-9% faster; still 1.6-1.75x the 4-wide time |

So on Linux at n = 30,000 PR 250's tiles do not remove PR 224's in-RAM cost of the 16-wide block:
X and the scatter buffer at 16 wide (3.8 MB each) still fit this machine's caches, where the PC's
n = 54,000 (6.9 MB) did not. The width rule (16-wide from 8 GB stored, whatever is resident) is
the open question for a resident matrix; the values agree to the digits printed at both widths.

### PR 238 before it merges: row 9 at 3.3x (2026-12-20, 06:57-07:09 UTC; Lane B item B5)
Same session, same files, `--balloon 10`. r2 is at dcb721c (it includes PR 224), and PR 238 is at
5e3667c (step 10: lazy sums, a relation's axis sums). Both were run by PR 238's `residency.py`.

| Row | Operation | PR 238 | r2 (dcb721c) | State |
|---|---|---|---|---|
| 9 | `(A + A) @ v`, 17 GB file | 54.4-55.6 s (4 runs; a first run took 273 s), 30.5 GB read, nothing written | **44.9-46.4 s** (4 runs), 32.3 GB read, 16.1 GB written, ~150 write-behind passes | **slower here (+20%)**: two passes over the file, one per term, at this disk's ~565 MB/s (`A @ v` alone 28.6 s on both). PR 238 measured 18.1 s against 35.5 on a faster disk. Writing nothing is the row's point; one pass needs the terms' panels summed (not built, MEMORY_PLAN "As built") |
| 9 | `sum(C, axis=1)`, n = 150,000 | **0.11-0.12 s**, +11 MB | 1.26-1.45 s, +1.36 GB | green |
| 9 | `(C + 2C) @ v`, n = 100,000 | **0.11 s**, +11 MB, nothing written | 8.8-10.0 s, 4.8 GB written | green |

Runs: 20261220T065716Z, 070253Z, 070504Z, 070651Z (PR 238) and 070154Z, 070353Z, 070602Z,
070749Z (r2). `A @ v`: 070844Z (PR 238) and 070916Z (r2).

### PR 238 with the one-pass sum: row 9 at 3.3x again (2026-12-20, 08:02-08:08 UTC; Lane B)
Same recipe, a fresh session (this disk read the 17 GB file at ~1.45 GB/s). r2 is at 7deda7e and
PR 238 at 2107992 (`(A + B) @ v` of two stored dense terms in one pass, each panel summed once).
Both were run by PR 238's `residency.py`, alternating, r2 first.

| Row | Operation | PR 238 (2107992) | r2 (7deda7e) | State |
|---|---|---|---|---|
| 9 | `(A + A) @ v`, 17 GB file | **13.0-15.7 s** (4 runs), 16.1 GB read (one pass), nothing written, +0.22 GB | 36.6-40.8 s (4 runs), 32.4 GB read, 16.1 GB written, 54-62 write-behind passes, +3.3 GB | **green: 2.7x faster**, one read of the file, nothing written. `A @ v` alone: 11.3 s (PR 238), 11.0 s (r2), so the sum costs 1.2-1.4x one read |

Runs: 20261220T080347Z, 080451Z, 080551Z, 080647Z (PR 238) and 080303Z, 080407Z, 080509Z,
080607Z (r2). `A @ v`: 080752Z (PR 238) and 080807Z (r2). The runs' `profile.measured_commit`
names the build; the file name carries the harness tree (2107992d).

### A write into a loaded file past the memory (catalog 559, #216 A13; 2026-12-20, cloud)
The 17 GB n = 46,000 float64 file loaded, 10 GiB balloon (3.3x), `residency.py --cases strided
--only 559:...`, r2 abe95e8 against this branch, same session. Runs 20261220T175721Z (r2),
20261220T175835Z (new).

| Write | r2 | new |
|---|---|---|
| `A[5] = 1.0` | 20.5 s, 16.1 GB read and written (the whole file copied) | 0.001 s, nothing written |
| `A[:, 5] = 1.0` | 20.6 s, 16.4 GB written | 2.3 s, 0.2 GB read (a page of each row), nothing written |
| `A[:, :8] = 0.5` | 19.9 s, 16.4 GB written | 0.89 s, 0.2 GB read, nothing written |

Windows is unchanged: its copy-on-write view is charged to the commit limit whole at the first
write and counted as private memory from then on, so that write still needs room for the whole
file (else the copy, as before). The Windows half needs a view per written range.


### A file's bands past the memory: PR 377 before it merges (2026-12-22, 10:10-11:05 UTC; cloud)

`python benchmarks/residency.py --cases file_bands --balloon 10 --guard-each 1024 --timeout 900`
(a new case: a dense int8 file, n = 80,000, 6.4 GB, read transposed, with the scorecard's row 4 on
the 17 GB float64 file), old = r2 6329d6b (before PR 348), new = PR 377's head ce7c718 (PRs 348
and 377), in turns on one machine (Xeon 2.80 GHz, 4 cores, 15 GB; slower disk than the scorecard's
machine above, so its times do not compare with that table). Runs
`benchmarks/db/Linux-x86_64-intel-xeon-2.80ghz-4c/20261222T10*_residency.json`: 101826Z, 102611Z,
104220Z old; 101007Z, 103627Z, 105310Z new.

| Row | old (three runs) | new (three runs) | read, old / new |
|---|---|---|---|
| `A.T.copy()` of the int8 file | 50.4, 43.4, 44.9 s | 114.7, 25.7, 27.8 s | 6.4 / 6.4 GB |
| `A.T.astype(int16)` of it | 65.3, 56.0, 68.4 s | refused (disk), 44.8, 45.4 s | 6.4 / 6.4 GB |
| `max(A.T, axis=1)` of it | 24.6, 21.2, 23.3 s | 10.7, 8.9, 8.3 s | 6.1 / 6.1 GB |
| `A.T.copy()` (float64, 17 GB) | refused (disk), 236.9, 249.8 s | refused (disk), 87.6, 85.3 s | 16.3 / 18.1 GB |
| `A + A.T` (float64, 17 GB) | 251.9, 233.1, 238.1 s | 356.2, 161.3, 160.4 s | 16.3 / 16.6 GB |

The first new run came right after the int8 file was made, with the disk nearly full (two rows
refused for space: the result and the 10 GiB kept free did not fit); its two slow rows did not
repeat. In the two clean pairs the new build is faster on every row: the float64 `A.T.copy()`
2.8x, `A + A.T` 1.5x, the int8 rows 1.3-2.6x (`max(A.T, axis=1)` may be PR 348's column lanes, not
the bands). Every row is one pass over its file on both builds: the extra page reads the read
gate counts for short runs (catalog 627) are served by the kernel's read-around here, with 5 GB
of page cache for a 6.4 GB file. The time goes to the number of bands (each one a walk over every
stored row), not to pages read twice.

### The scorecard on Windows, and which rows use the mapping (2026-12-22, 13:12-14:20 UTC; the PC)

The "before" measurement for explicit reads and writes everywhere (R2.md, the decisions of 22
December). The maintainer's PC (i9-10850K, 20 threads, 34 GB, one NVMe drive, Windows, MSVC), no
balloon: new = r2 5ee3a67, old = 8fc80e6 (about 200 commits older; the build of af0fdf8 that was
planned as the old side was not made, by a quoting error of the run's script, so this is not a
before / after of one PR). The run is partial: the script's watchdog cut the n = 54,000 group
short on both builds (new: 23 of 25 rows; old: up to `save_npy`), and the old side at 80,000 has
the `pc_queue` rows only. A queued job repeats the old side on af0fdf8. Runs
`benchmarks/db/Windows-AMD64-intel-core-i9-10850k-3.60ghz-20c/20261222T*_75a31af2_residency.json`:
131236Z (new, 54,000), 133050Z (old, 54,000), 134853Z (new, `pc_queue`, 80,000), 135554Z (old,
the same), 141127Z (new, scorecard rows at 80,000).

At n = 54,000 the file is 22.2 GiB with 27 GB of memory free: it fits the page cache, so these
rows show the disk and the route, not memory pressure. At n = 80,000 (48.8 GiB) the file is 1.8x
the free memory.

| Row | n | old | new | device read, old / new (file = 1) | route, new |
|---|---|---|---|---|---|
| `A @ v` | 54,000 | 9.4 s | 9.7 s | 1.0 / 1.0 | mapping |
| `A.T @ v` | 54,000 | 9.4 s | 9.5 s | 1.0 / 1.0 | mapping |
| `sum(A)` | 54,000 | 14.2 s | 14.3 s | 1.0 / 1.0 | mapping |
| `sum(A, axis=0)` | 54,000 | 15.2 s | 15.2 s | 1.0 / 1.0 | mapping |
| `sum(A.T, axis=0)` | 54,000 | 15.7 s | 12.0 s | 1.0 / 1.0 | mapping |
| `A + 1` | 54,000 | 61.3 s | 33.7 s | 1.6 / 1.0 | mapped read, explicit write |
| `A @ X` (4 and 64 columns) | 54,000 | 9.6, 11.2 s | 9.4, 10.7 s | 1.0 / 1.0 | mapping |
| `A @ A` (30,000) | 30,000 | 164.0 s | 150.6 s | 1.0 / 1.0 | mapping |
| `A + A.T` | 54,000 | 124.2 s | 20.7 s | 5.3 / 1.0 | mapped read, explicit write |
| `A.T.copy()` | 54,000 | 92.8 s | 34.1 s | 1.0 / 1.0 | mapped read, explicit write |
| `eigvalsh(S, k=4)` | 54,000 | 87.1 s | 84.1 s | 1.0 / 1.0 | mapping |
| `trace(A @ A)` | 54,000 | 21.9 s | 12.9 s | 1.0 / 1.0 | mapping |
| `save(A)` | 54,000 | 30.8 s | 28.9 s | 1.0 / 1.0 | explicit read and write |
| `save_npy(A)` | 54,000 | 36.3 s | 35.7 s | 1.0 / 1.0 | explicit read and write |
| `A += 1` | 54,000 | not run | 30.8 s | - / 1.0 | mapped read, explicit write |
| `max(A, axis=0)` | 80,000 | 218.0 s | 44.6 s | 4.2 / 1.0 | mapping |
| `argmax(A, axis=0)` | 80,000 | 181.6 s | 74.4 s | 4.5 / 1.0 | mapping |
| `sum(A, axis=0)` | 80,000 | 33.0 s | 32.7 s | 1.0 / 1.0 | mapping |
| `max(A.T, axis=1)` | 80,000 | 183.7 s | 65.2 s | 4.3 / 1.1 | mapping |
| `A += 1` on the loaded file | 80,000 | 179.5 s | 83.9 s | 1.7 / 1.0 | mapped read, explicit write |
| `A @ v`, `A.T @ v` | 80,000 | not run | 21.8, 21.5 s | - / 1.0 | mapping |
| `sum(A)`, `sum(A, axis=0)` | 80,000 | not run | 30.2, 33.1 s | - / 1.0 | mapping |
| `A + 1` | 80,000 | not run | 63.1 s | - / 1.0 | mapped read, explicit write |
| `A + A.T` | 80,000 | not run | 53.6 s | - / 1.0 | mapped read, explicit write |
| `A.T.copy()` | 80,000 | not run | 74.5 s | - / 1.0 | mapped read, explicit write |

The route column is the kernel log's `io.*` entries of the call (`io_routes` in the run file) and
the process's own read counter: a row with no `io.explicit` entry and 0 bytes read by the process
read its file through the mapping (the device read one file). Today only `save` and `save_npy`
read explicitly; every full-size result is written explicitly (`io.write.explicit`, the written
bytes the result's size); every other read is the mapping. The old build wrote its results through
the mapping too (0 bytes written by the process, 1.3-1.8x the result written by the device).

What it says:
- Reductions down the stored columns read the file once now (`max(A, axis=0)` 4.9x faster, 4.2
  file reads before; `argmax` 2.4x; `max(A.T, axis=1)` 2.8x). `argmax` and `max(A.T, axis=1)` are
  still 1.7x and 1.5x `max(A, axis=0)`'s time for the same bytes.
- Results written explicitly: `A + A.T` 6.0x, `A.T.copy()` 2.7x, `A + 1` 1.8x, `A += 1` 2.1x.
- Reads through the mapping run at 2.2-2.4 GiB/s where one thread's work is light (`A @ v`: 22.2
  GiB in 9.5 s, 48.8 GiB in 21.8 s), the same on both builds; `sum` is at 1.5-1.6 GiB/s. Whether
  that is the drive's speed is not measured here (the `disk_raw` case, queued).
- `A += 1` on a loaded file still writes a second file: 48.8 GiB written to a new temporary
  (`temp_files_peak` 1) and the loaded file's modification time unchanged. Faster than before
  (83.9 s against 179.5 s) but the copy catalog 559 names is still made at this size.

### The scorecard on Windows again: af0fdf8 against r2 9203afb (2026-12-22, 15:25-17:39 UTC; the PC)

The run above repeated with the planned old side, by two jobs of the PC's queue, no step cut:
old = af0fdf8 (r2 before PR 331, the sprint's start), new = r2 9203afb (with PRs 348 and 377).
Same machine, files and settings. Runs `20261222T152951Z` (old, 54,000), `154855Z` (old,
`pc_queue`, 80,000), `160227Z` (old, scorecard rows at 80,000), `161359Z` / `163333Z`
(`scorecard_pc`: `A @ A` at 54,000 on r2 5ee3a67 / on old), `170214Z` (new, 54,000), `172048Z`
(new, `pc_queue`), `172719Z` (new, rows at 80,000). `170044Z` and `173821Z` are the `disk_raw` case
failing in its own setup (a wrong variable in the benchmark script, fixed since): no speed in them.

| Row | n | af0fdf8 | r2 9203afb | device read, old / new (file = 1) |
|---|---|---|---|---|
| `A @ v`, `A.T @ v` | 54,000 | 9.6, 9.7 s | 9.5, 9.6 s | 1.0 / 1.0 |
| `sum(A)`, `sum(A, axis=0)` | 54,000 | 14.3, 15.3 s | 14.4, 15.3 s | 1.0 / 1.0 |
| `sum(A.T, axis=0)` | 54,000 | 15.8 s | 11.8 s | 1.0 / 1.0 |
| `A + 1` | 54,000 | 32.1 s | 27.9 s | 1.0 / 1.0 |
| `A @ X` (4 and 64 columns) | 54,000 | 9.9, 11.4 s | 9.7, 11.4 s | 1.0 / 1.0 |
| `A @ A` (30,000) | 30,000 | 169.3 s | 169.2 s | 1.0 / 1.0 |
| `A + A.T` | 54,000 | 20.7 s | 20.6 s | 1.0 / 1.0 |
| `A.T.copy()` | 54,000 | 34.6 s | 32.0 s | 1.0 / 1.0 |
| `eigvalsh(S, k=4)` | 54,000 | 90.0 s | 84.7 s | 1.0 / 1.0 |
| `trace(A @ A)` | 54,000 | 13.8 s | 14.0 s | 1.0 / 1.0 |
| `save(A)`, `save_npy(A)` | 54,000 | 29.2, 33.1 s | 29.5, 30.8 s | 1.0 / 1.0 |
| `A += 1` | 54,000 | 37.7 s | 33.2 s | 1.0 / 1.0 |
| `(A + A) @ v` | 54,000 | 19.3 s | 19.5 s | 1.0 / 1.0 |
| `A @ B` in RAM (8,000) | 8,000 | 2.99 s | 3.00 s | - |
| `max(A, axis=0)` | 80,000 | 172.6 s | 43.7 s | 4.2 / 1.0 |
| `argmax(A, axis=0)` | 80,000 | 185.8 s | 75.8 s | 4.5 / 1.0 |
| `sum(A, axis=0)` | 80,000 | 33.0 s | 33.7 s | 1.0 / 1.0 |
| `max(A.T, axis=1)` | 80,000 | 179.1 s | 45.7 s | 4.4 / 1.0 |
| `A += 1` on the loaded file (`pc_queue`) | 80,000 | 100.1 s | 66.9 s | 1.0 / 1.0 |
| `A @ v`, `A.T @ v` | 80,000 | 21.6, 21.9 s | 21.4, 21.7 s | 1.0 / 1.0 |
| `sum(A)`, `sum(A, axis=0)` | 80,000 | 30.2, 33.0 s | 30.7, 33.5 s | 1.0 / 1.0 |
| `A + 1` | 80,000 | 85.5 s | 65.4 s | 1.0 / 1.0 |
| `A + A.T` | 80,000 | 66.9 s | 55.3 s | 1.0 / 1.0 |
| `A.T.copy()` | 80,000 | 94.0 s | stopped by the guard | 1.0 / - |
| `A += 1` | 80,000 | 131.6 s | 66.6 s | 1.0 / 1.0 |
| `A @ A` (`scorecard_pc`) | 54,000 | 1,135.6 s | 1,135.2 s (r2 5ee3a67) | 6.6 / 7.2 |

What it says:
- The sprint's gain on this machine is in the reductions down the stored columns (3.9x, 2.5x and
  3.9x: one read of the file where there were 4.2-4.5) and in the writes past the memory at
  80,000 (`A += 1` 2.0x and 1.5x, `A + 1` 1.3x, `A + A.T` 1.2x). Where the file fits the page cache
  (54,000) the two builds are within 15% on every row but `sum(A.T, axis=0)` (1.3x).
- The 6x and 2.7x of the first table (`A + A.T`, `A.T.copy()` at 54,000) were made before
  af0fdf8: that build already writes its results explicitly (the routes of its rows are the new
  build's).
- `A @ A` at 54,000 is unchanged at 19 minutes: 7 reads of its 22 GiB operand and 4 result sizes
  written by the device.
- `A.T.copy()` at 80,000 on r2 9203afb was stopped by the run's guard after a 120 s pause (the
  machine's commit room 1.91 GiB, under the 2 GiB floor); it ran in 74.5 s on r2 5ee3a67 and
  94.0 s on af0fdf8 under the same guard. One run, not repeated yet: either PR 377's bands (the
  only change to that route between the two r2 commits) commit more on Windows, or another
  process held the room.
- Reads through the mapping are 2.2-2.4 GiB/s on every build (`A @ v`). The drive's own speed is
  still not measured (the failed `disk_raw` rows).

### Linux against Windows on one r2 commit, as shares of each drive's speed (2026-12-22, 17:00-19:00 UTC)

r2 9203afb on both. Windows: the PC above (20 threads, 24 GB free, NVMe), the file 22.2 GiB at
n = 54,000 (fits the page cache) and 48.8 GiB at 80,000 (2x the free memory); runs `170214Z`,
`172048Z`, `172719Z`, the drive's speed `175934Z`, `180152Z`, and `A.T.copy()` at 80,000 again
(`180825Z`-`181434Z`, below). Linux: the cloud container (4 cores, 15 GB, a 10 GiB balloon: 5 GB
free), the file 16.1 GiB at n = 46,000 (3.3x the free memory); runs
`benchmarks/db/Linux-x86_64-intel-xeon-2.80ghz-4c/20261222T182826Z` (drive), `182959Z`
(scorecard rows), `184958Z` (`pc_queue`), `185412Z` (drive again). The machines differ in
everything, so the seconds do not compare; the column that does is the file's bytes per second
as a share of what the same drive gives a plain sequential read of the same file through the
page cache (`disk_raw`, `raw:read(cache)`).

The drives, MiB/s (two readings each):

| | read, page cache | read, direct | write 8 GiB, cache + fsync | write, direct |
|---|---|---|---|---|
| Windows, the PC's NVMe | 2,311, 2,216 | 2,867, 2,796 | 1,415, 681 | 816, 698 |
| Linux, the cloud disk | 450, 503 | 509, 547 | 1,285, 1,274 | 1,551, 1,294 |

Shares below use 2,260 MiB/s (Windows) and 475 MiB/s (Linux).

| Row | Linux, 46,000 | share | Windows, 54,000 | share | Windows, 80,000 | share |
|---|---|---|---|---|---|---|
| `A @ v` | 47.7 s | 71% | 9.5 s | 104% | 21.4 s | 101% |
| `A.T @ v` | 54.4 s | 63% | 9.6 s | 103% | 21.7 s | 100% |
| `sum(A)` | 43.7 s | 78% | 14.4 s | 69% | 30.7 s | 70% |
| `sum(A, axis=0)` | 45.5 s | 75% | 15.3 s | 64% | 33.5 s | 65% |
| `sum(A.T, axis=0)` | 39.6 s | 86% | 11.8 s | 84% | - | - |
| `max(A, axis=0)` | 45.7 s | 74% | - | - | 43.7 s | 49% |
| `argmax(A, axis=0)` | 50.9 s | 67% | - | - | 75.8 s | 28% |
| `max(A.T, axis=1)` | 44.9 s | 76% | - | - | 45.7 s | 47% |
| `A @ X` (4 columns) | 51.6 s | 66% | 9.7 s | 101% | - | - |
| `A + 1` | 53.6 s | 63% | 27.9 s | 35% | 65.4 s | 33% |
| `A += 1` | 60.2 s | 56% | 33.2 s | 30% | 66.6 s | 32% |
| `save(A)` | 62.6 s | 54% | 29.5 s | 33% | - | - |
| `A.T.copy()` | 102.1 s | 33% | 32.0 s | 31% | 80.4, 92.5 s | 27%, 23% |
| `A + A.T` | 162.5 s | 21% | 20.6 s | 48% | 55.3 s | 39% |
| `(A + A) @ v` | 122.8 s | 28% | 19.5 s | 50% | - | - |
| `trace(A @ A)` | 181.7 s | 19% | 14.0 s | 70% | - | - |

What it says:
- **Plain reads reach the drive's speed on Windows** (`A @ v`, `A.T @ v`, `A @ X`: 100-104% of
  a buffered sequential read, through the mapping) **and 63-71% on Linux**. The drive past the
  page cache is 25% faster than through it on Windows (2.8 against 2.3 GiB/s): that is the room
  explicit unbuffered reads have there.
- **Reductions are the processor's, not the drive's, on Windows**: `sum` 65-70%, `max(A, axis=0)`
  and `max(A.T, axis=1)` 47-49%, `argmax` 28% of the drive, where Linux's slower disk hides the
  same work (67-78%). `argmax` at 1.7x `max`'s time for the same bytes is the outlier.
- **Rows that write a full-size result** run at 30-35% of the read speed on Windows: the file
  read and the result written on one drive at about 0.75 GiB/s each way, which is that drive's
  write speed (0.7-1.4 GiB/s). So they are at the drive's speed for writing; Linux, whose disk
  writes faster than it reads, is at 54-63%.
- **Linux is far behind on the rows that read across the stored order past the memory**:
  `A + A.T` 21%, `trace(A @ A)` 19%, `(A + A) @ v` 28% of its drive, against 39-70% on Windows.
  Not like for like (the Linux file is 3.3x its free memory with 5 GB to work in, the Windows one
  2x with 24 GB), but these three are the rows to look at first on Linux.
- `A.T.copy()` at 80,000, r2 9203afb against r2 5ee3a67, two runs each in turns: 92.5 and 80.4 s
  against 129.2 and 78.6 s; no guard stop (the stop in the table above did not repeat; 22 GB of
  commit room before each run). The spread between runs of one build is the drive's (its write
  readings differ by 2x). 9203afb's peak is 20.3-20.6 GB, 5ee3a67's 17.8-18.4 GB.

### The scorecard on Windows at r2 3785a42 (with PR 391): `argmax` down the columns reads the file 3.8 times again (2026-12-22, 18:31-20:01 UTC; the PC)

The PC's queue, same machine, files and settings as the tables above; r2 3785a42 (PR 391, the
reductions' one split, merged) against r2 9203afb of 17:00 UTC. Runs `20261222T183816Z` (the
drive: 2,250 / 2,870 MiB/s read, 1,453 / 684 MiB/s write, as before), `184046Z` (scorecard at
54,000), `195304Z` (`pc_queue` at 80,000). The scorecard rows at 80,000 were not run (the job's
time ran out: see `det` below). One run of each; the drive's writes differ by 2x between runs.

| Row | n | r2 9203afb | r2 3785a42 | device read, before / now (file = 1) |
|---|---|---|---|---|
| `max(A, axis=0)` | 80,000 | 43.7 s | 36.3 s | 1.0 / 1.0 |
| `max(A.T, axis=1)` | 80,000 | 45.7 s | 36.1 s | 1.0 / 1.0 |
| `sum(A, axis=0)` | 80,000 | 33.7 s | 33.7 s | 1.0 / 1.0 |
| `argmax(A, axis=0)` | 80,000 | 75.8 s | **151.1 s** | 1.0 / **3.8** |
| `A += 1` on the loaded file | 80,000 | 66.9 s | 130.5 s | 1.0 / 1.0 |
| `A + 1` | 54,000 | 27.9 s | 43.1 s | 1.0 / 1.0 |
| `A += 1` | 54,000 | 33.2 s | 35.3 s | 1.0 / 1.0 |
| `save(A)`, `save_npy(A)` | 54,000 | 29.5, 30.8 s | 31.8, 37.6 s | 1.0 / 1.0 |
| the other rows at 54,000 | 54,000 | | within 5% | 1.0 / 1.0 |
| `det(A)` | 54,000 | refused (0.01 s) | 680 s | - / 19 |
| `solve(A, v)` | 54,000 | refused | 693 s | - / 20 |
| `inv(A)` | 54,000 | refused | over 1,800 s (stopped) | - / 41 so far |

- **`argmax(A, axis=0)` regressed**: 2.0x slower and 185 GiB read from the device for a 48.8 GiB
  file, the 3.8 reads it had before PR 348 (af0fdf8: 185.8 s, 4.5 reads). `max(A, axis=0)` and
  `max(A.T, axis=1)` kept their one read and got 20% faster, so it is `argmax`'s accumulator
  alone that left the column lanes in PR 391's split. Not noise: the read count says so.
- `A += 1` on the loaded file (2.0x) and `A + 1` (1.5x) read and wrote the same bytes as before;
  with one run each and a drive whose write speed varies 2x they may be the drive. To repeat.
- `det`, `solve` and `inv` of a matrix past the memory now compute where they refused (the
  slab linear algebra): about 19-20 reads of the file for `det` and `solve` in 11 minutes each.
  They are why this run of the scorecard took 72 minutes.

The same on Linux (the cloud container, the 16.1 GiB file at n = 46,000, 10 GiB balloon), r2
9203afb against PR 391's head dbbc1ba, in turns; runs
`benchmarks/db/Linux-x86_64-intel-xeon-2.80ghz-4c/20261222T203410Z` (new), `204002Z` (old),
`204136Z` (new), `204513Z` (old):

| Row | r2 9203afb (two runs) | with PR 391 (two runs) | read, before / now (file = 1) |
|---|---|---|---|
| `argmax(A, axis=0)` | 45.5, 46.8 s | 163.8, 168.4 s | 1.0 / 3.0 |
| `max(A, axis=0)` | 41.8, 45.1 s | 173.1, 42.3 s | 1.0 / 1.0 |

`argmax` is 3.6x slower and reads the file three times on Linux too: the regression is the
route's, not the system's. (`max`'s first new run, 173 s with one read, was the first measurement
after the container had been busy; it did not repeat.) To reproduce:
`python benchmarks/residency.py --cases pc_queue --only "argmax(A,axis=0)" --n 46000 --balloon 10 --dir DIR`.
