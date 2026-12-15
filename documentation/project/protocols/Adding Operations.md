# Protocol: Adding or Changing an Operation

**Status:** authoritative. PyCauset runs on the CPU only.

**Objective:** an operation that is correct for *every* dtype × structure × view × storage
combination by construction, fast where it matters, and provably so: measured, not hoped.

Why this protocol exists: the code base grew operation by operation, each with branches for
the combinations its author thought of, private copies of the view rules, silent NumPy
fallbacks and result caches. Every unplanned combination was its own unplanned path, so the
same classes of bug kept appearing in new places (review FINDINGS F-064…F-086). The procedure
below makes new combinations correct by construction, and the atlas proves it.

## 1. The shape of every operation

```
Python operator / pycauset.f()        thin binding: no logic, no NumPy
        │
entry function (one per operation)    src/math/*.cpp   e.g. elementwise_entry, dispatch_matmul
   1. validate shapes
   2. result dtype = promotion::resolve(op, dtype_a, dtype_b)     (the NumPy rule)
   3. structure rules (declared list, see §3)
   4. normaliser: bring each operand to a kernel contract         (math/Normaliser.hpp, §4)
        │
kernel(s) with a written contract     src/compute/cpu/ (CpuMatmul.cpp, ...), src/math/ (the map and zip families)
   accept exactly what the contract says; throw on anything else
```

Worked examples: `dispatch_matmul` (`src/math/LinearAlgebra.cpp`) and `CpuSolver::matmul`
(`src/compute/cpu/CpuMatmul.cpp`), review F-080: five rules and four kernel contracts replaced
~25 front-end branches and 9 device fallbacks. `elementwise_entry` (`src/math/LinearAlgebra.cpp`)
and the zip family (`src/math/ZipFamily.hpp`): the entry decides the result's dtype and class,
the family runs one loop per operator over two value readers; no kernel per class or dtype.

## 2. Step by step

### Step 1: write down the semantics (NumPy is the oracle)

- What NumPy returns for the same logical arrays: values, result dtype, and where it raises.
  PyCauset matches NumPy unless a documented PyCauset rule says otherwise (bit operands
  counting: `bool + bool` is int8, `bool @ bool` an integer count, `C @ C` of a causal matrix
  int8 / int16 / int32 by its size; integer results widening by their value bounds instead of
  wrapping, `OverflowError` only past 64 bits); such rules live in
  [[internals/DType System|DType System]].
- The result dtype comes from `promotion::resolve` (`core/PromotionResolver`). If the op
  needs a new rule, add it there, not in the op.
- `bit`: state whether the op is bitwise (stays packed), numeric (widens) or an error.

### Step 2: add it to the atlas first

Add one `Op(...)` line to `OPS` in `tests/atlas/atlas.py` with its NumPy reference. Then:

```
PYTHONPATH=python python -m tests.atlas.report <op>   # every cell of the op
```

The atlas runs the op in every dtype × structure × view × storage cell (and dtype/structure
pairs for binary ops) and classifies each: ✓ fast kernel, ○ generic (per-element virtual
reads), N NumPy round trip, ✗ wrong, — raises where NumPy answers. Before the op exists,
every cell is —: that is the work list.

### Step 3: the entry function

One function per operation (`src/math/`). In order:

1. Shape checks. Raise `std::invalid_argument` with the NumPy-style message.
2. `const DataType r = promotion::resolve(...)`.
3. Structure rules (§3), each a few lines.
4. The normaliser (§4): convert each operand once to what the kernel accepts, then call it.

The entry function does not cache, does not call NumPy, and has no
`try { fast } catch { fallback }`.

### Step 4: the kernels and their contracts

The normaliser (`include/pycauset/math/Normaliser.hpp`, design in
`review/features/NORMALISER.md`) runs in the entry, once per operand, before any kernel:

- `rows_operand(m)`: what row-reading kernels take (element-wise ops, comparisons). A view over
  causal bits (`k * C`, `C ± C.T`) is packed (one parallel pass); an operand no row reader
  reads (a window of a structured class) is written out; everything else stays as it is,
  because the readers apply transposition, factors and conjugation themselves. Pass
  `keep_bit_views` when a kernel reads the bits directly (two closures).
- A dtype step where the operation compares or combines in a common dtype: convert only the
  operand whose every value the other dtype holds, keeping its structure; never widen both to
  64 bits. (The zip family needs no step: it reads each operand in the compute dtype a tile at
  a time; `resolve_compare` in PromotionResolver picks the narrowest exact one.)

A kernel then states its contract and declines (returns false / falls through) outside it.
The last kernel of a family is the bulk row kernel, which takes every normalised operand, so
there is no element-by-element path; a contract violation there is a `std::logic_error`.

- One kernel per *family*, templated on the element type: `dense_kernel<T>` for every
  float, complex and integer T, not one hand-written loop per dtype pair.
- A comment above each kernel states its contract: which classes and dtypes, which view
  flags it reads natively (typically transposition and a real scale factor), what it
  writes. Anything else is a contract violation: throw, never guess.
- Kernels read storage through typed pointers or the shared readers (§4), never through
  the virtual `get_element_as_double/complex` in a loop (the atlas counts those calls as ○ generic).
- Linear algebra (factorisations, eigen problems, det): the entry normalises with
  `convert(a, lapack_dtype(...))`; the kernel is one LAPACK template over float, double,
  complex<float>, complex<double> whose contract is "plain dense in the LAPACK dtype"
  (`compute/cpu/CpuLinalg.cpp` is the pattern: `?syevd`/`?heevd`, `?geev`, `?potrf`,
  `?geqrf`; the LU is `LuFactor.hpp`). Single precision stays single precision, as in NumPy.
- Integer arithmetic: element-wise `+ - *` and products (`@`, `dot`) do not wrap: when a result
  could leave NumPy's dtype (judged from the operands' value bounds, `math/ValueBounds.hpp`;
  DType System §5.1) it gets the smallest wider integer dtype that holds it, and past 64 bits
  `OverflowError`.
- Determinism: parallel reductions sum fixed blocks in a fixed order (see `block_sum` in
  CpuSolver.cpp), so results do not depend on the thread count.
- Long calls (Ctrl-C and the progress line; `core/LongRun.hpp`, guide: Storage and Memory,
  "Long calls"). Every call can take long at some size, so every kernel lets the user stop it:
  a loop runs through `ParallelFor` (its pieces read the stop flag) or calls
  `core::long_run_tick(fraction)` / `core::long_run_check_interrupt()` at least every ~0.5 s;
  a BLAS call that can pass ~1 s goes in panels (`gemm_watched` in CpuMatmul.cpp; the LU's
  column panels; `trsm_right`'s row panels); a single LAPACK routine that cannot be split goes
  through `cpu::blocking(Work::..., flops, ...)` (`compute/cpu/WorkEstimate.hpp`), which
  gives the line its estimate and the Ctrl-C notice its "stops in about N s".

### Step 5: the binding

`src/bindings/bind_*.cpp`: convert arguments, call the entry function, return. No second
entry point for the same operation (one path for `+` and `+=`, F-086); no NumPy; no
result caching. The engine call goes through `without_gil_sized(elements, ...)` (or
`released_and_watched`; `bindings_common.hpp`): past 2^18 operand elements it runs on a worker
thread the calling thread watches, which is what makes Ctrl-C and the progress line work. Its
name: a public Python function, CausalSet method and heavy matrix method is named
automatically (`_internal/operation_names.py`; add a `LABELS` entry when the function's own name
does not read well, "eigvalsh" -> "eigenvalues"); an operator or method bound directly in C++
holds a `core::OperationName` for the call.

### Step 6: the gates (all must pass before the commit)

| Gate | Command | Requirement |
|---|---|---|
| Correctness | `pytest tests/atlas` | 0 ✗ cells, no regression against `review/atlas/atlas.json.gz` |
| Paths | `python -m tests.atlas.report` | ○ generic only where a finding explains it |
| Speed | `python -m tests.atlas.timing <op>` | the operation's median over its fast-tier cells ≥ 0.9× NumPy, and no fast-tier cell below 0.5× outside the written exceptions (`GATE_EXCEPTIONS`; the report's gate section says PASS or FAIL) |
| Suites | `pytest` (testpaths: engine, blockmatrix) and `PYCAUSET_LAZY=0 pytest tests/engine` | pass |
| Regressions | `tests/engine/test_regressions.py` | a test per bug fixed, grouped by subject; an F-id in its name where the bug has one |

Commit the regenerated `review/atlas/ATLAS.md`, `atlas.json.gz` and `TIMING.md` with the op.

### Step 7: documentation

- The function's docstring (semantics, result dtype, result structure, raises), then
  `python tools/gen_api_docs.py`: the page in `documentation/docs/functions/` is generated
  from it. A method is described on its class page, by hand.
- `CHANGELOG.md` for user-visible behaviour.
- If the op needed a new structure rule or kernel family, say so in the entry function's
  comment block (it is the operation's specification).

## 3. Structure rules

A structure rule exists when the *result* has a structure (triangular @ triangular is
triangular) or when the structure changes the algorithm's cost (diagonal @ diagonal is O(n),
a bit matrix stays packed). Each rule:

- covers every dtype the structure's class exists for, not one or two (the old matmul had
  "triangular" for float64 and int32 only);
- states when it applies (e.g. both upper triangular, no window) and otherwise falls
  through to the dense rule;
- states any deviation from NumPy. Skipping structural zeros differs from NumPy only where
  a skipped `0 * inf` would be `nan`; say so.

The structure comes from the operand's **class** (`TriangularMatrix`, `DiagonalMatrix`, …),
never from a flag or assertion (the old `properties` store is removed, F-092).

## 4. Shared tools: use these, never re-derive them

| Need | Tool | Where |
|---|---|---|
| The value of an element through its view | `view_value(raw, factor, conj)` | `include/pycauset/math/ViewValue.hpp` |
| An operand as plain dense of dtype T (every class, every view, typed) | `convert(a, dtype)` (the one normaliser; `Keep::Dense` is the default) | `math/ScalarOps.hpp` (uses `read_wide`, `math/ViewRead.hpp`) |
| Same dtype, view folded into storage (bit stays bit) | `write_out(a)` (= `convert(a, a's dtype)`) | `math/ScalarOps.hpp` |
| Logical rows / the diagonal, typed, O(rows) memory (reductions, element-wise, streaming) | `read_rows(a, i0, i1, out)` / `read_diagonal(a, out)` (int64, double or complex128 buffers; the diagonal at an offset into complex64 too) | `math/ViewRead.hpp` |
| Stored values of rows in bulk, the class's own element type (no view applied; for kernels that apply the factor themselves) | `raw_rows<T>(typed, i0, i1, out)` | `math/RawRows.hpp` |
| A structured matrix from another matrix's stored region (same dtype, exact) | `pack_as(a, structure)` | `math/ScalarOps.hpp` |
| NumPy's LAPACK dtype (linalg entries) | `lapack_dtype(a, b)` | `math/LinearAlgebra.hpp` |
| Dtype conversion keeping structure | `convert(a, dtype, Keep::Structure)` | `math/ScalarOps.hpp` |
| Does the operand carry any view? | `is_plain(a)` | `math/ScalarOps.hpp` |
| The operand as the row kernels read it (bit views packed, unreadable ones written out) | `rows_operand(a)` | `math/Normaliser.hpp` |
| Can the row reader read it? | `rows_readable(a)` | `math/ViewRead.hpp` |
| Bulk reads in the operand's own type, a tile of rows (or in place when plain dense) | `tile::bulk_readable<T>`, `tile::read_tile<T>` | `math/TileRead.hpp` |
| Rows and a column range of any operand as a new dense matrix (bits shifted by words) | `window_copy(a, rows, c0, width)` | `math/ScalarOps.hpp` |
| Positions of a dense matrix gathered (a grid, or 1-D) or written, a mask's positions, rows x columns of any row-readable class | `gather_dense`, `gather_dense_points`, `scatter_dense`, `mask_positions`, `gather_rows` | `math/Gather.hpp` |
| Scheduling a copy loop: on the calling thread below 2^17 elementary steps, else in blocks sized so the pool really goes parallel (`ParallelFor` runs inline below 32 items) | `ParallelBlocks(n, work_per_item, f)` | `core/ParallelUtils.hpp` |
| Bit helpers: 64 bits from any offset, 8 bits to bytes, one of two values per 0 / 1 byte without a branch (a `?:` or a bit times a value per element is a branch on random bits), 64 x 64 transposes, mirror the upper triangle | `bits64_at`, `unpack_bits`, `select_by_bytes`, `transpose_bits64`, `mirror_upper_bits` | `math/RawRows.hpp` |
| Typed traversal of any class (one dispatch, then typed `get`) | `visit_matrix(m, f)` / `visit_vector` | `core/DTypeDispatch.hpp` |
| A vector as a 1 × n matrix (one implementation for both) | `as_row_matrix(v)` | `math/VectorOps.hpp` |
| Result dtype | `promotion::resolve(op, a, b)` | `core/PromotionResolver.hpp` |

The view rule is `value = conj?(raw · factor)`, with integer factors wrapping, real storage
times a real factor in real arithmetic, and a +0.0 antisymmetric diagonal. It is written once,
in `ViewValue.hpp`. Four hand-written copies of it existed and two were wrong (F-086): do not
write a fifth.

## 5. Forbidden

- NumPy as a backend (`np.linalg.*` behind a PyCauset call). NumPy is the oracle.
- Silent fallbacks: `try { fast } catch { slow / NumPy }`. Errors surface.
- Choosing a path or a result from anything but the class, the dtype, the view and the values;
  caching results outside the derived-value cache (`math/DerivedCache.hpp`) (F-081, `review/features/DERIVED_CACHE.md`).
  One exception: where every path gives the same answer by construction, resources (memory,
  disk, measured costs) may choose the path. The order layer is built for this (its families
  compute exactly: [[internals/Order Layer|Order Layer]]); a row pass's memory waves already do it.
- Per-dtype or per-class copy-paste branches where a template over the element type works.
- A private copy of the view rule.
- Guesses deciding results: sampling or heuristics may only produce warnings.
- `get_element_as_*` loops in kernels.
- `warnings.warn(..., stacklevel=N)` in the Python layer: a fixed level breaks when a call
  goes through one more pycauset frame. `_internal/warnings.warn(message, category)` points at
  the user's line.
- A loop or BLAS call that cannot be stopped by Ctrl-C (Step 4, "Long calls").

## 6. Performance notes

- A vector is one long row: a kernel that splits work by rows runs on one thread for it. Split
  long rows into spans (a bool vector times 2.5 ran 8x slower than NumPy that way).
- Every operand-sized scratch buffer is storage (a temporary matrix, §7), even inside a kernel.
- Read operands where they are, through the view, rather than copying them first: a fresh
  operand-sized buffer pays its first-touch page faults (8 MB: ~3 ms, several NumPy passes over
  the same data; a scaled float64 vector's dot took 8 ms in its two copies,
  read in place, 0.5 ms). Dense operands: the strided reader (`StridedReader`), `view_value` per element.
- An O(n²) conversion in front of an O(n³) kernel is acceptable only if it is typed. A
  virtual-call conversion costs ~100× a BLAS flop and dominates up to n in the thousands
  (F-083).
- For O(n²) operations a conversion doubles the cost: read the common views (transposition,
  real factor) natively in the kernel.
- Parallelise over flat blocks, not rows: a vector is one row.
- Per-call overhead of the Python layers is measured in `TIMING.md` (per-call table).

## 7. Out of core

There is no separate out-of-core path: kernels run on the operands' storage, which may be a
mapped file, and write a result placed like any new object (RAM or file). A kernel must not
copy a whole operand into heap memory; if it needs a work buffer of operand size, allocate it
as storage (a temporary matrix), so it is placed like one. See
[[internals/Out of Core.md|Out of Core]].

## Definition of done

- [ ] Semantics written down (NumPy reference; any deviation documented).
- [ ] Atlas entry; `pytest tests/atlas` passes (0 ✗, no regression).
- [ ] Generic cells explained by findings; the timing gate passes for the op (median ≥ 0.9× NumPy, no fast-tier cell below 0.5×).
- [ ] Entry function with structure rules + normaliser; kernels with written contracts.
- [ ] No forbidden pattern (§5).
- [ ] Suites pass in both lazy modes; regression tests for bugs found.
- [ ] API docs and CHANGELOG updated; atlas reports committed.
- [ ] A new or changed binding: the stub regenerated (`PYTHONPATH=python python tools/gen_stub.py`;
      `tests/engine/test_typing.py` fails while it is stale).

## See also

- [[project/protocols/Adding Types|Adding Types]]: new structures and dtypes
- [[internals/Order Layer|Order Layer]]: causal-set code (its "Extending it" section)
- [[internals/DType System|DType System]]: promotion, overflow, bit rules
- [[project/protocols/NumPy Alignment Protocol|NumPy Alignment Protocol]]
- `review/features/ATLAS.md`: the atlas design
