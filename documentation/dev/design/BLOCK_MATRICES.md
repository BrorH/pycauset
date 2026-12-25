# R2 group J: block matrices (design, for the maintainer's approval)

R2.md §0 J (maintainer, 2026-12-16): a revamp of `BlockMatrix`, its scope and design after
group A. The maintainer asked to start it on 2026-12-17. This page is the scope and the design;
steps 1 and 2 (§5) and the engine class (§6, §8) are built.

## 1. Where we are (r2 at 9de28fd)

- **Pure Python over engine leaves.** `_internal/blockmatrix.py` (816 lines), `thunks.py`
  (166), `submatrix_view.py` (137), `block_persistence.py` (187); `tests/blockmatrix` (2,000
  lines, 10 files). Experimental since R1 (R1.md, 2026-12-05: "wanted later: the engine is
  there"). ~15,600 random grids agreed with the assembled matrix (the bug catalog, tester G).
- **What it answers:** `@`, `+ - * /` with a matrix or a scalar, `-`, the six comparisons,
  `.T` / `.conj()` / `.H`, element reads, step-1 slices (a sub-grid, no copy), export, print,
  save / load, pickle. Results are `ThunkBlock`s (lazy, evaluated once per block).
- **What it refuses** (`ops._refuse_block`, Block Matrices.md): every function of one matrix
  (`sum`, `trace`, `norm`, `det`, `inv`, `solve`, the eigensolvers, `svd`, `materialize`, the
  ufuncs: `np.exp(B)`, `abs(B)`, `B ** 2`), vectors (`B @ v`), writes (`B[0, 0] = 1`), `copy`,
  `astype`, `len`, bitwise operators.
- **Its own copies of the engine's rules,** which is what the revamp removes:
  1. **Its own staleness rule.** A block result pins the versions of everything it read and
     raises `StaleThunkError` after a write; the engine's lazy results instead hold
     copy-on-write clones (LAZY.md §2, §7: value semantics, `B = 2 * A; A[0, 0] = 9` leaves
     `B` unchanged). Two rules for one question, and the block one is the "one result cache
     outside the derived-value cache" (DERIVED_CACHE.md).
  2. **Its own operation tables.** `_SCALAR_OPS`, `_COMPARE_OPS`, `_leaf_elementwise`'s
     if-chain, `_block_elementwise`, `_block_map` and the scalar path each list operations by
     hand. Every element-wise operation the operator layer gains (group B: `//`, `%`, `<<`,
     `clip`, `round`, the ufuncs already in `ufuncs.FUNCTIONS`) needs a block line too, or
     it is refused.
  3. **Its own dtype guesses.** `_promote` asks a debug binding, `_scalar_dtype` evaluates a
     1 x 1 probe, and `_cast_leaf` re-derives when an integer leaf may be cast (catalog 40).

## 2. The design in one paragraph

A block matrix stays a **Python grid of engine matrices** (not an engine class: the engine's
operation on each leaf is already the one path, and a C++ grid would duplicate the planner).
Every operation on a grid is lowered by **one rule per shape of operation**: *tile-wise*
(element-wise maps and zips, any arity, scalars broadcast: refine the operands to a common
partition, apply the public engine operation to each tile), *product* (`@`, today's
`block_matmul`), and *combine* (reductions: the engine reduction per leaf, then the engine
reduction of the partial results). The block layer names no operation: the tile-wise rule takes
the engine callable (`operator.add`, `np.exp`, `pc.clip`), so a new engine operation works on
grids with no block code. Lazy blocks hold **copy-on-write clones** of their leaves taken at
creation, as the engine's lazy results do, so a block result has value semantics and
`StaleThunkError` goes.

## 3. The pieces

### 3.1 Value semantics (deletes the staleness machinery)
A `ThunkBlock` captures `leaf.copy()` of every engine leaf it reads (O(1): shared storage,
copy-on-write, Architecture.md "Views are values") instead of version pins. A later write to a
leaf copies that leaf's pages and leaves the thunk's snapshot as it was. `set_block` on a grid
replaces a reference, so results made earlier keep the old block. Deleted: `StaleThunkError`
(its class page, its export), `_VersionPin`, `_get_version`, `_extend_staleness_sources`, the
grid's `version`, the save policy "stale thunks fail save". Memory: a snapshot costs nothing
until the leaf is written, then one copy of the written pages, the same cost and rule as the
engine's lazy products (LAZY.md §7: depth and pinned bytes bounded, else evaluate).

### 3.2 Tile-wise lowering (replaces four orchestrators and two tables)
`_tilewise(fn, *operands, dtype)`: scalars stay scalars; matrices become 1 x 1 grids; all grids
are refined to the union of their partitions; output block (i, j) is a thunk of
`fn(*tiles_ij)`. `+ - * /`, comparisons, `-B`, `B ** k`, `abs`, the ufuncs (`__array_ufunc__`
answers with the same names as `ufuncs.py` and returns `NotImplemented` for the rest), and
group B's operations as they land are one line each that hands `fn` over. `.T` / `.conj()` /
`.H` stay a map with the grid transposed.

### 3.3 The result dtype from the engine's rule
The thunk's dtype comes from the engine's declared dtype rule for `fn` (the operator layer's
`promotion::resolve*`, exposed once as a binding that takes an operation name and operand
dtypes), not from a 1 x 1 probe. Each tile is cast to that dtype by the engine before the
operation, as today, so a block result equals the operation on the assembled matrix. The integer
rule (DType System §5.1: an integer result widens by its values) keeps question 40's answer:
the dtype is the operands' until a block evaluates.

### 3.4 Reductions by combining (new; after group A)
`sum`, `prod`, `min` / `max`, `any` / `all`, `count_nonzero`, `trace` (diagonal blocks only),
`norm('fro')`: the engine reduction of each leaf, then the engine reduction of the partials.
Integer and bool results are exact. Float sums combine per-leaf sums; the gate is the atlas's
comparison with NumPy on the assembled matrix (question 3 if it does not hold).

### 3.5 A grid as an operator (new; after group A)
`B @ v` and `B @ V` (vectors and blocks of vectors) as a sum over block rows, and the grid
accepted by the operator-taking functions (`eigvals_arnoldi`, the block Krylov solver behind
`matrix_block_multiply`, R2.md §2 "one abstraction for anything that multiplies blocks of
vectors"). This is the use that needs block matrices: a spectrum of a matrix whose blocks are
causal matrices, identities and diagonals, never assembled.

### 3.6 The basics
`copy`, `astype`, `len`, element and slice writes (into the leaf: copy-on-write applies), as
the dense classes answer them. Functions that need the whole matrix (`det`, `inv`, `solve`,
`qr`, `lu`, `cholesky`, `svd`) keep refusing; a block algorithm (Schur complement) for any of
them is a later item, if a workload asks.

## 4. What stays, what goes

| Stays | Goes |
|---|---|
| `BlockMatrix` grid, partitions, refinement, sub-grids | `StaleThunkError`, version pins, the grid `version` |
| `SubmatrixView` tiles (engine slices of leaves) | `_SCALAR_OPS`, `_COMPARE_OPS`, `_leaf_elementwise` |
| `block_matmul` (fixed k order, IO hints) | `_block_elementwise`, `_block_map`'s scalar path, `_scalar_dtype` probe |
| `ThunkBlock` (lazy, evaluated once, pickles as its value) | `_promote` through `_debug_resolve_promotion` |
| The persistence format (sidecar directory) | the save rule for stale thunks |
| Refusals for whole-matrix linear algebra | refusals for ufuncs, reductions, vectors, `copy`, `astype`, `len` |

## 5. Steps (each one PR, deleting what it replaces, net lines reported)

1. **Value semantics** (§3.1). Done (maintainer, 2026-12-17: decision 1 below, yes). The
   snapshot is the engine's read-only clone (`_read_only_view`, O(1)); the stale-thunk tests
   are value-semantics tests.
2. **Tile-wise lowering** (§3.2, the existing operations only, no new ones). Done:
   `_tilewise`.
3. **Dtype from the engine's rule** (§3.3). Needs one binding; waits for group A's dtype layer
   to settle the entry it reads from (handoff 13).
4. **Ufuncs, `**`, `abs`, bitwise on grids** (§3.2 extended): new answers, so after group A.
5. **Reductions** (§3.4), **operator form** (§3.5), **basics** (§3.6): after group A, one PR
   each, with atlas rows for block grids (a grid of every class x dtype against the assembled
   matrix).
6. Docs: Block Matrices.md, the Matrix Guide's block section, the class page; "experimental"
   dropped when 1-5 are in and the atlas rows are green.

Steps 1 and 2 are refactors of Python that only the block layer uses: they add no operation
and touch no engine file, so they can run beside group A.

## 6. The deeper fit: a grid as an engine class (decided 2026-12-17)

The maintainer (2026-12-17): the block structure may be redesigned to fit the current system
and the plans; no code has to be kept. §2-§5 keep the grid in Python and lower each operation
onto its leaves, which still leaves a second orchestration layer beside the engine (its own
laziness, refinement, dtype resolution, IO hints, persistence). The engine's own structures
make that layer unnecessary:

- **The grid is a storage layout of the shared reader** (OPERATOR_LAYER.md §3.1). `values(m,
  tile)` already has one implementation per layout and reads closures and lazy products through
  their own tile producers. A `BLOCK` structure (`core/Types.hpp`) whose storage is the
  partitions plus the leaves (each any engine class) produces a tile by handing it to the leaf
  that holds it, or by stitching the leaves a tile crosses. Every family kernel (map, zip,
  reduce) then reads a grid with no block code, and the 15,600-grid oracle becomes atlas rows.
- **Its pattern is the leaves' patterns** (Pattern.hpp): a block of zeros is a structural zero
  (a block-diagonal or block-triangular grid is skipped where the pattern says so), an identity
  leaf is two-valued. The algebra decides the result class as for every class: an operation
  with `f(0) = 0` keeps a grid with its leaves' classes; one without gives a dense result, or a
  grid of dense leaves when the entry function keeps the partition (the decision a class
  answers through ClassQuestions, by tag).
- **Products are the operator abstraction** (R2.md §2, `matrix_block_multiply`): `B @ X` is a
  sum over block rows of leaf products, each through the leaf's own route (bits, BLAS, the
  order layer's families). The eigensolvers and the block Krylov solver take a grid like any
  other operator: a complex grid reaches the top-k solvers' real arithmetic leaf by leaf (each in
  its class, a Pauli-Jordan leaf still a closure over its bits, an all-zero leaf the zero matrix
  with no storage), and the exact symmetry question answers a tile its class decides without
  reading it (Decompositions.cpp `complex_as_real`, StructureChecks.cpp `mirrored`, ClassQuestions.hpp `holds_structure`).
- **Zero blocks hold no storage:** `None` in `pc.block` / `pc.matrix` grids (and `0` in `pc.matrix`) is
  the zero block its block row and column size, an identity scaled by 0 (`shapes.zero_blocks`): no
  new class, every operation reads it as an identity (O(min(m, n)) products and reductions); a write
  into it stores that leaf. It stays one: a zero factor folds into any later factor (view_leaves_range),
  and it is a structural zero all through, by one definition, `pattern::zero_result` (Pattern.hpp):
  a map or conversion with f(0) = 0 (`.real`, `.imag`, `astype`, a grid's `copy()`), a scalar
  product, an element-wise product and a matrix or vector product with it give the zero of the
  result dtype (`ObjectFactory::create_zero`), 0 against inf / nan, not its hidden diagonal's
  0 * inf. A bool one is stored bits (a bool identity holds no factor).
- **Laziness, persistence and the cache are the engine's:** a grid result is an engine lazy
  result (LAZY.md), saved by the container format (one payload section per leaf, not a sidecar
  directory), cached in the derived-value cache.
- **What goes:** `blockmatrix.py`'s orchestration, `thunks.py`, `submatrix_view.py`,
  `block_persistence.py` and the sidecar format, `ops._refuse_block` (a grid is an engine
  matrix: each function either has a route or refuses as for any class). What stays in Python:
  construction (`pc.matrix` of a grid), `get_block` / `set_block`, printing.

Cost and order: this is engine work across the reader, the pattern, the entry functions and
persistence, so it runs after group A (the reader and the families it plugs into must be
final). §5's steps 1-2 are not wasted: value semantics is the engine's rule, and the tile-wise
rule is the Python shape of "every operation reads tiles". If the maintainer takes this route,
§3.3-§3.6 are not built in Python; they come with the engine class.

## 7. Decisions (maintainer, 2026-12-17)

The maintainer: "pick the one decision that adds the most optimal and fundamental block matrix
implementation that fits the C++ engine the best". Settled on that rule:

1. **Value semantics instead of `StaleThunkError`** (§3.1): yes; done.
2. **Scope**: every operation the engine has, through §6 (the grid is an engine class), not the
   Python list of §3.3-§3.6. Whole-matrix linear algebra (`det`, `inv`, `solve`, the
   factorizations) answers or refuses as for any class; a block algorithm for one is added only
   as that class's route, if a workload asks.
3. **Float reductions**: no block rule. The reduce family reads a grid's tiles like any
   matrix's, with the same accumulation, so a grid reduces as the assembled matrix does.
4. **Experimental label**: dropped when §6 is in and the atlas has block rows, all equal to
   NumPy on the assembled matrix.
5. **The grid as an engine class (§6)**: yes, after group A. §3.3-§3.6 and §5's steps 3-5 are
   not built in Python; the next block work is §6, starting when group A is done.

## 8. As built (§6, 2026-12-18)

§6 is in: `BlockMatrix` is an engine class (`Structure::BLOCK`, `matrix/BlockMatrix.hpp`), and
the Python orchestration (`blockmatrix.py`, `thunks.py`, `submatrix_view.py`,
`block_persistence.py`, `ops._refuse_block`) is deleted. Where it differs from the sketch above:

- **The reader reads a grid** (`values::Reader`), so reductions and whole-matrix linear algebra
  take it with no block rule (decision 3).
- **Element-wise operations and products** are lowered in one place, `math/BlockOps.cpp`
  (`tilewise`, `matmul`): each tile is the operation's own entry on the leaves' tiles, so the
  leaves' classes are kept by the engine's structure rules rather than by a grid pattern. A
  pattern for the grid (skipping zero blocks) is not built; it is a faster route, added if a
  workload asks.
- **Results are eager**, like every other operation; `ThunkBlock` laziness is gone.
- **Persistence**: one container file, each leaf a section of it (nested grids nested), no
  sidecar directory.
- **The atlas has block rows** (`tests/atlas`, structure `block`: a grid of mixed classes with a
  transposed leaf), all equal to NumPy on the assembled matrix, so the experimental label is
  dropped (decision 4).
