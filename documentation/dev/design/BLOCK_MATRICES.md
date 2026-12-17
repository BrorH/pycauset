# R2 group J: block matrices (design, for the maintainer's approval)

R2.md §0 J (maintainer, 2026-12-16): a revamp of `BlockMatrix`, its scope and design after
group A. The maintainer asked to start it on 2026-12-17. This page is the scope and the design;
nothing in it is built yet, and nothing here touches the engine files group A is migrating.

## 1. Where we are (r2 at 9de28fd)

- **Pure Python over engine leaves.** `_internal/blockmatrix.py` (816 lines), `thunks.py`
  (166), `submatrix_view.py` (137), `block_persistence.py` (187); `tests/blockmatrix` (2,000
  lines, 10 files). Experimental since R1 (R1.md, 2026-12-05: "wanted later: the engine is
  there"). ~15,600 random grids agreed with the assembled matrix (VERIFY tester G).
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
     1 x 1 probe, and `_cast_leaf` re-derives when an integer leaf may be cast (VERIFY 40).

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

1. **Value semantics** (§3.1). Engine-free. Tests: the stale-thunk tests become value-semantics
   tests (write after creation: the result keeps the old values; save works).
2. **Tile-wise lowering** (§3.2, the existing operations only, no new ones). Engine-free;
   expected net negative.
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

## 6. Decisions for the maintainer

1. **Value semantics instead of `StaleThunkError`** (§3.1)? Recommended: yes. It is the
   engine's rule everywhere else, it removes an error users must handle, and save of a block
   result never fails. The alternative keeps the raise (no memory for snapshots, but a second
   rule).
2. **Scope**: §3.2-3.6 (every element-wise operation, reductions, the operator form, the basics;
   whole-matrix linear algebra still refused)? Recommended: yes. Narrower: 3.2 and 3.5 only.
3. **Float reductions**: if combining per-leaf sums differs from NumPy on the assembled matrix
   in the last bits, accept it (documented, as float32 sums already are) or sum each block row
   exactly (ExactSum.hpp lanes)? Recommended: accept, documented, unless the atlas shows it
   beyond the existing float tolerance.
4. **Experimental label**: drop it when steps 1-5 are in? Recommended: yes.
