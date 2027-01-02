# Protocol: Adding or Changing an Operation

**Status:** authoritative (R2 operator layer). PyCauset runs on the CPU only.

**Objective:** an operation that is correct for *every* dtype × structure × view × storage
combination by construction, that meets the speed rule ([[internals/Architecture|Architecture]],
"The two halves of an operation"), and that adds no code per dtype or per class. Most operations
are a few lines: a functor and an entry function.

## 0. Before you start

1. **Does it exist already?** Many NumPy names are in: look in `__all__`
   (`python/pycauset/__init__.py`), the map functions (`FUNCTIONS` in
   `python/pycauset/_internal/api/ufuncs.py`), the two-operand functions (`FUNCTIONS` in
   `_internal/api/binary.py`), the atlas's `OPS` (`tests/atlas/atlas.py`) and
   [[guides/Differences from NumPy|Differences from NumPy]]. Changing an operation that exists
   follows this page too: its entry, its gates and its rows in §1b.
2. **Is it in scope now?** The plan of record (named in `CLAUDE.md`) decides what is built when. New
   functions wait unless it lists them.
3. **Read §1b** before you design anything: the systems listed there are the ones an operation
   breaks without an error at its own tests.

## 1. How an operation runs

```
Python function / operator             thin: arguments, no loop over values, no NumPy
        │
entry function                         src/math/*.cpp: one per operation
   result dtype   promotion::resolve*  (the NumPy rule, widened by value bounds for integers)
   result class   the family, from the operation's algebra (Pattern.hpp), or a structure rule
   compute dtype  promotion::compute_dtype_for
        │
a family                               src/math/{Map,Zip,Reduce}Family.hpp: one loop each
   reads every operand through the value reader (src/math/Values.hpp: every class, view,
   window, transpose, bit matrix), runs the operation's functor on the stored part of the
   result only, in parallel, with Ctrl-C and progress, in RAM or on disk
        │
the dtype rulebook                     include/pycauset/math/DtypeRules.hpp
   everything that differs by dtype (NaN tests, complex order, widening, wrapping arithmetic)
```

**What the Python layer may do** (`_internal/api/`): check and normalise arguments, choose which
engine call answers (an integer `nanvar` is `var`), compose engine calls the way NumPy defines the
function (`var` = the engine's sum of squared deviations / (n - ddof); `nanmean` = `nansum` /
the count), and issue the warnings NumPy issues at that level. It never touches values: no loop
over elements, rows or lines, no NumPy array of the operand's size, no per-dtype branch. A
composition that reads the operand twice where one engine pass would do belongs in the engine (a
reduction's accumulator). (Maintainer decision, 2026-12-21.)

What you do **not** write: a loop per dtype, a branch per structure, view handling (factors,
conjugation, transposes, windows), bit-matrix handling, threading, Ctrl-C, out-of-core. The
family and the reader do all of it, once.

## 1b. Everything an operation touches besides its functor

In the first five rows the entry states something (a dtype rule, an algebra) and the family
and the reader do the rest. From **Grids** on, the entry does the work itself unless it says otherwise.
Each row is a system that was added for a reason (the bug it names) and that an operation
can miss with every one of its own tests passing. The last column says what notices a miss.
If nothing notices it, your PR description must say how you checked it.

| System | What the operation does | Described in | What catches a miss |
|---|---|---|---|
| Dtypes | result dtype from `promotion::resolve*`, compute dtype from `compute_dtype_for`, every dtype difference asked of `rules::Rules<C>` (§4) | [[internals/DType System]], `documentation/dev/Dtype Exceptions.md` (the branches that stay) | atlas; `check_dispatch` |
| Structure | the result class from the algebra (§5), never a flag or a rule for one operation | §5; `src/math/Pattern.hpp`, `core/StructureResolver.hpp` | atlas |
| Views | read through the value reader; never re-derive the view rule | `include/pycauset/math/ViewValue.hpp` | atlas (views `T`, scaled, conj, windows) |
| Threads, Ctrl-C, progress | loops through `ParallelFor` (the families do); a long BLAS call in panels; one LAPACK call through `cpu::blocking` (`include/pycauset/compute/cpu/WorkEstimate.hpp`) | [[internals/Out of Core]], "Ctrl-C and progress" | nothing in a PR's CI: add a row to `tests/engine/test_ctrl_c.py` |
| Bit matrices | the reader hands out bits and counts (`repeat`): never unpack a causal matrix to bytes or to dense | ReduceFamily.hpp's header; [[internals/Order Layer]] for questions about the order | atlas `path` column (`written-out`, `generic`); speed gate's bit cases |
| **Grids** (`BlockMatrix`) | the entry's first line: `if (auto g = block::tilewise(a, [&](const MatrixBase& x) { return op(x, ...); })) return g;`. Not where an element of the result depends on elements of other leaves (a scan, a sort): the value reader reads a grid as one operand | [[internals/Block Matrices]], "Operations that return grids" | atlas structure `block` |
| **Memory plan** | an entry that allocates more than its result (temporaries, a copy, LAPACK workspace, a basis, a loop's tiles on every thread) declares a `Cost` and makes a `core::Plan` before its first allocation. A result or temporary is declared in it and made by the plan (`cost.result(shape, How, reads)`, `cost.temp(...)`, `plan.make(id)`: the families do it for their operations). A kernel's own buffers (`core::PoolScratch`) are stated before they are taken: `cost.scratch<T>(count, core::Per::Thread)`, or `scratch_plan` / `reading_plan` where the route is known only below the entry (MEMORY_PLAN.md §3.8); one that is not is reported "late" by the I/O check. Working memory is claimed (`budget::Claim`), and fit is asked of the budget (`budget::fits`); no code reads the machine's free memory | [[internals/Memory and Data]], "The plan at the entry"; `documentation/dev/design/MEMORY_PLAN.md` §3.1-3.2 | `tools/check_memory.py` (CI): memory figures read outside the budget, and its per-file ratchet for a new `budget::` question, `is_file_backed()` route switch, read hint, write-behind report or file system call outside core (reading, writing and "does it fit" are one shared piece each: EXPLICIT_IO.md, "The end state"); `tests/scale/test_no_quadratic_ram.py` (CI, Linux) only for the operations it lists: add yours |
| **Reads in stored order** | an operand is read front to back in its storage order: a transposed or mirrored half by tiles, never one element per stored row. A measurement the operation needs (an integer range, NaN or inf, a checksum) is taken on that same read, never by a pass before it. Stored offsets are computed only where the access planner computes them (`ACCESS_PLANNER.md` §3, being built) | `documentation/dev/design/ACCESS_PLANNER.md` | the read gate `python -m tests.atlas.reads` (≤ 1.5 reads per stored page): CI (batch and `full-ci` PRs, Linux) on bool, int8 and float64 against the committed snapshot; every dtype locally |
| **Disk routes** | the values never depend on where an operand lives, on the route the plan chose or on the thread count: panels, tiles and split points are a function of the shape only. A kernel that scans large storage front to back reads it through the stored-rows source, `io::StoredRows` (core/StoredRows.hpp: `for_each` for panels, a `Cursor` per worker for scans; explicit reads past the memory, 64 MiB and up); a result loop written by hand writes through the one stored-data object, `io::Stored` (core/Stored.hpp: `write` / `done` / `finish` for any piece of stored rows; its typed view `rows<T>()` handles a packed row's padding and the structural diagonal), over `core/RangeWriter.hpp` (`choose_write_route`). The explicit sink writes a stripe once every byte of it is put, so a loop writes the result's rows in order, a band at a time: column spans that each run down every row before the next starts hold the whole result in memory | [[internals/Out of Core]], "Execution", "Explicit reads", "Explicit writes" | nothing at test sizes: the atlas's files are small, so they never leave RAM and never take the explicit route. Test past the memory with [[docs/functions/pycauset.set_memory_limit.md|pycauset.set_memory_limit]] (`tests/engine/test_out_of_core.py`) |
| `out=` and in place | the families write into a `core::Destination` when one is open; an entry that makes its result itself gets `out=` only as a copy | `include/pycauset/core/Destination.hpp`; MEMORY_PLAN.md §3.6 | engine tests of `out=` |
| Lazy results | an operand may be pending (a lazy product or sum, LAZY.md L3, L5): reading its storage realizes it, so nothing is needed unless the operation can use the recipe instead. Realizing the user's lazy object is outside the call's plan (`Plan::Outside`) | `documentation/dev/design/LAZY.md` §2, L3 | CI's `PYCAUSET_LAZY=0` run (lazy against eager) |
| Writes | an operation that writes into an existing object calls `ensure_unique(runs)` with the byte runs it writes, which copies a shared storage, charges a loaded file's written pages and bumps the version (dropping its derived values); it honours the object's write policy (`PersistentObject::WritePolicy`; a causal set's matrix goes through `order::edit_violation`) | [[internals/Memory and Data]], "Snapshot immutability" | `tests/engine/test_derived_cache.py`, the in-place and aliasing regressions |
| Derived values | a result worth keeping (an eigenvalue list, a determinant) goes through the derived cache only, keyed on the storage it depends on | `documentation/dev/design/DERIVED_CACHE.md`; `math/DerivedCache.hpp` | review |
| Kernel log | each route names itself: the family's tag argument (`"map.taylor_cos"`), or `debug_trace::set_last("...")` in a route of your own. The atlas classifies cells from it, and [[docs/functions/pycauset.last_io_trace.md|pycauset.last_io_trace]]`(op)` shows it with the plan | [[internals/Architecture]] ("DebugTrace"); `python -m tests.atlas.cell` | the atlas `path` column |
| Warnings and errors | a C++ exception type per error class (MemoryError from `storage_error`, OverflowError, ...); Python warnings through `_internal/warnings.warn(message, category)` with a PyCauset category; the engine never prints | [[internals/Warnings & Exceptions]] | `tests/engine/test_warnings.py` (the engine never prints) |
| GIL | the binding runs the call through `without_gil(kEarly, body, arguments...)` (bindings_common.hpp), which gives the body views of the operands, releases the GIL and watches the call (Ctrl-C, progress) past a size. Writes into objects Python can see keep the GIL | [[internals/Bindings & Dispatch]] | nothing: review |
| Python surface | the public function in `_internal/api/<area>.py`, its import and `__all__` in `__init__.py`, its signature in `__init__.pyi` (written by hand for functions; `gen_stub.py` writes only the classes), a doc page (`gen_api_docs.py` from the docstring). The progress line is named after the function automatically; add a `LABELS` entry in `_internal/operation_names.py` where the name does not read well. That name is the operation's row in `include/pycauset/core/Operators.inc`: add `ROW("<label>", Rest, <its steps>, "")` in sorted order (`test_operator_table.py` fails without it). A step is the contract `once`: each operand read once, the result written once, no temporary file. A style that reads more (`Tiles`, `Slabs`, `Sweeps`), or an exemption, is a declared exception: its PR waits, yellow, for Bror's own sign-off (documentation/dev/design/SIGNOFF.md), which is not the author's to give ([[project/protocols/Adding Shared Layers|Adding Shared Layers]]) A NumPy ufunc reaches it through `ufuncs.py` / `binary.py`'s `FUNCTIONS` | [[internals/Bindings & Dispatch]], "Adding a binding" | `test_api_surface.py` (doc page, stub), `test_typing.py`, `test_api_docs.py` |
| Vectors | a vector is a 1 x n matrix to the families (`as_row_matrix`); state what NumPy gives for 1-D operands | §8 | atlas structure `vector` |
| Windows | the MSVC rules in `CLAUDE.md` (no `__int128`, no `small` / `near` / `far`, lambdas in generic lambdas, `PoolScratch` for tile buffers) | `CLAUDE.md`, "Windows rules" | CI's Windows build |

## 1c. Reads, measurements, the memory plan and the budget: how they fit

Four systems decide how an operation touches memory and disk. Each has one owner; an operation
goes through them, never around them. Values never depend on any of them (only routes, places and
read order do).

| System | Owns | What you do | What catches a miss |
|---|---|---|---|
| **Access planner** (`math/Access.hpp`; ACCESS_PLANNER.md) | where the stored values are and the order they are read in: `Layout` (the only stored-offset arithmetic: `at`, `stored_row`, `offset`, `stored()`, `first`), `plan(L, region)` (pieces in stored order: a direct run of a stored row, or a mirror piece gathered from up to 32 stored rows side by side), `read()` (each logical row of a piece; a triangle's structural zeros as null runs), `band_rows(L, out_bytes)` (rows of a band whose mirror runs are 32 KB, so each stored page is read about once a band, and whose result stays under 64 MB in RAM; a file's bands are as tall as the runs ask where `budget::fits` has room) | In a family: nothing (map, zip and reduce read through it). In a route of your own that reads a symmetric, triangular or transposed dense operand by logical rows: `read_pieces`, `for_each_piece_row` and `piece_band_rows` (`math/ViewRead.hpp`), or `values::Reader::piece` over `access::plan` (the reader applies the view and the mirror rule, `Reader::mirror`), in bands of `band_rows`. A selection (rows, columns, points) is sorted first and read in bands (`row_bands` in Gather.cpp). Never a loop of `read_rows` over the rows of a transposed or mirrored operand, never a stored offset computed by hand | the read gate (`python -m tests.atlas.reads`; CI (batch and `full-ci` PRs) on bool, int8, float64 against the snapshot, every dtype locally); `tools/check_dispatch.py`'s `packed_offsets` (the offset table, or triangle-number arithmetic by hand) and `dense_origin` (`row_offset() * stride` by hand) counts (baselines only go down) |
| **Measurements on the read** (`math/Reductions.hpp`: `MeasuredReads`, `measured`) | a value range an integer result dtype depends on, taken while the kernel reads: every reader of a measured operand adds what it hands out to the operand's probe; at the end of the scope a storage whose readers handed out at least `Layout::stored()` values keeps its extremes, closed with what the layout does not store (a triangle's zeros) and the class's mirror rule | An operation whose result dtype depends on value bounds (`int_range`) computes under `measured({&a, &b}, compute, packed)` and computes again wider only where the range asks for it; it never calls a scan first. A packed operand counts only with `packed` (a kernel that reads its stored part only) | the read gate (a pass before the kernel reads 2.0 per page); engine tests of the bounded dtypes |
| **Memory plan** (`core/MemoryPlan.hpp`; MEMORY_PLAN.md §3.2) | the route, the result's place (RAM or file) and the route's claim, decided once at the entry | An entry that allocates more than its result (temporaries, a copy, LAPACK workspace, a basis) declares a `Cost` and makes a `core::Plan` before its first allocation | `tests/scale/test_no_quadratic_ram.py` (CI, Linux; add your case) |
| **Budget claims** (`core/MemoryBudget.hpp`; MEMORY_PLAN.md §3.1) | the one ledger of working memory: `budget::Claim` (RAII; a nested call draws from its caller's with `sub`), `budget::fits` | Working memory (panels, LAPACK workspace, temporaries) is a claim, from the plan or `budget::claim(min, want, what)`; panel sizes come from the claim. Never read the machine's free memory. The planner's per-band scratch (`core::PoolScratch`, bounded by `access::bands`: 64 MB in RAM, unclaimed; a file's taller bands claim the rest, `Bands::claim`, held by the caller for its band loop) | `tools/check_memory.py` (CI) for memory figures read outside the budget |

How they meet: the plan chooses the route and the place and grants the claim; inside the route
the planner fixes the read order (bands of `access::bands`, panels of the claim, their boundaries from
`Layout::offset`: `ooc/Panels.hpp`); a measurement rides on those reads. A miss in one of them
passes every value test: the read gate and the scale test are where it shows.

Checklist for a new route (the rows above, in the PR description where CI does not check them):
- [ ] Every operand is read through the reader or the planner's pieces, in stored order; `python -m tests.atlas.reads <op>` at ≤ 1.5 for every dtype, or a budget (`KNOWN` for one cell, `RULES` for a route) with its reason. A budget is for a route chosen for RAM speed where the storage cannot page (the symmetric family's line reductions below n = 6,144); it comes with an engine test that the route taken where it can page reads about once (`test_reduce_mirrored_reads.py`).
- [ ] No stored offset outside `Layout`; `check_dispatch` passes.
- [ ] Any value range the result needs is measured on the kernel's own read (`measured`).
- [ ] Memory beyond the result: a `Cost`, a `core::Plan`, claims; a case in `test_no_quadratic_ram.py`.
- [ ] A PR that makes cells pass regenerates the read-gate snapshot (4 shards, then `--merge`; §6).

## 2. Which family?

Pick by the *shape of the computation*, not by the subject:

| The computation | Family | The operation is | Examples |
|---|---|---|---|
| one value in, one value out, per element (any parameters fixed for the call) | **map** (`MapFamily.hpp`) | a functor `f(x)` + its algebra | `exp`, `sqrt`, `abs`, `A + s`, `astype`, `A ** k`, a Taylor polynomial of order n |
| two operands, per element (NumPy broadcasting) | **zip** (`ZipFamily.hpp`) | a functor `f(x, y)` | `+ - * /`, `== < ...`, `& \| ^`, `maximum`, `hypot`, `arctan2` |
| many values to one (or one per row / column) | **reduce** (`ReduceFamily.hpp`) | an accumulator | `sum`, `min` / `max`, norms, `any` / `all`, `count_nonzero`, `mean` |
| a running value along each line, every prefix kept | **the once-through loop** (`StreamFamily.hpp`; `documentation/dev/design/STREAM_FAMILY.md`) | a step: `span`, `repeat`, `across` | `cumsum`, `cumprod`, `nancumsum`, `nancumprod` |
| matrix products, solves, factorisations, eigenproblems | linear-algebra routes (BLAS / LAPACK, the bit products) | a route in `LinearAlgebra.cpp`, `Decompositions.cpp` | `@`, `solve`, `eigvalsh`, `det` |
| a question about the causal order (relations, intervals, chains, links) | the order layer's families | a question on a family ([[internals/Order Layer|Order Layer]], "Extending it") | `C @ C` counts, interval sizes |

Nearly every NumPy function is in the first three rows. Things that look different usually
are not:
- **Extra arguments** (a base, an order n, a tolerance) are fields of the functor: `M ** k` is
  the map of `IntPow{k}` (ElementwiseMath.cpp). The family never sees them.
- **Different input and output dtypes** (`isnan` gives bool, `abs` of complex gives a real) are
  the functor's return type and the entry's result dtype.
- **A function of a matrix and a scalar** (`A + s`, `clip(A, lo, hi)`) is a map: the scalar is a
  field.

### No family fits

Some shapes have no family yet: sorts, index results (`argmax`
with positions, `where`), gathers by data. For those:

1. **Stop.** Do not write a private loop or a new family for one operation.
2. Write a one-page design note in `documentation/dev/design/`: the shape of the computation, at
   least three NumPy operations that would use the family, why no existing family can express
   them, and its accumulator or functor contract.
3. The project owner approves it. Then the family is added and its file name goes into
   `FAMILIES` in `tools/check_dispatch.py`. CI fails on any `src/math/*Family.hpp` not on that
   list.

A family is shared infrastructure for dozens of operations. "My operation is special" is
almost never a reason for one.

## 3. Adding a map operation, worked example

A hypothetical `pc.taylor_cos(M, n)`: the Taylor polynomial of cos of order n, element-wise.

**1. Semantics.** Result dtype as for `np.cos` (`promotion::resolve_float`: bool / int8 →
float16, int16 → float32, larger ints → float64, floats keep theirs). Values: the polynomial,
evaluated by Horner's rule.

**2. The functor** (next to its relatives, e.g. `src/math/ElementwiseMath.cpp`):

```cpp
// The Taylor polynomial of cos of order n: sum over k <= n / 2 of (-1)^k x^(2k) / (2k)!.
struct TaylorCos {
    int n;
    template <typename C>
    static constexpr bool accepts = std::is_floating_point_v<C> || values::is_complex_v<C>;
    template <typename C>
    C operator()(C x) const {
        const C x2 = x * x;
        C sum(1);
        for (int k = n / 2; k >= 1; --k) sum = C(1) - x2 / C((2 * k - 1) * (2 * k)) * sum;
        return sum;
    }
};
```

`accepts` lists the compute types it has a loop for. Anything a dtype changes beyond that
goes through the rulebook (`rules::Rules<C>`), never an `if constexpr` on the type (CI counts
those: `tools/check_dispatch.py`). The same goes for a structure or a named dtype compared in an
operation's own file (`m.get_structure() == ...`, `dt == DataType::FLOAT64`) and a named `cls::`
question: they are counted per file and may only go down (`tools/dispatch_ratchet.json`); a new
rule is asked of the shared layer (the rulebook, StructureResolver, the class questions).

**3. Its algebra** (`pattern::Algebra`, Pattern.hpp): what it does to zero and to signs. This
picks the result's class for every structure, so state it exactly.
- `zero`: is f(0) = 0? Here f(0) = 1: **false**, so a triangle or diagonal gives a dense result.
- `parity`: 1 odd, 2 even, 0 neither. Here a polynomial in x²: **2**, so an antisymmetric
  matrix gives a symmetric one.
- `conj` (an int): +1 when f(conj z) = conj f(z) and reals map to reals, -1 when
  f(conj z) = -conj f(z) (Hermitian <-> skew-Hermitian, as z -> 1j z), 0 otherwise. Real
  coefficients: **+1**, so a Hermitian matrix stays Hermitian.
- `branch_cut`: false (no cut).

**4. The entry function:**

```cpp
std::unique_ptr<MatrixBase> taylor_cos(const MatrixBase& a, int n) {
    if (n < 0) throw std::invalid_argument("taylor_cos: the order must be >= 0");
    const DataType result = promotion::resolve_float(a.get_data_type());
    const DataType compute = promotion::compute_dtype_for(result, a.get_data_type(), promotion::Compute::Math);
    return map::unary(a, pattern::Algebra{false, 2, 1, false}, compute, result, TaylorCos{n}, "map.taylor_cos");
}
```

**5. The grid line:** a `BlockMatrix` operand is answered leaf by leaf. Add, as the entry's
first line, `if (auto g = block::tilewise(a, [&](const MatrixBase& x) { return taylor_cos(x, n); })) return g;`
(BlockOps.hpp; every entry in ElementwiseMath.cpp has it).

**6. The binding:** one `m.def` through `without_gil(kEarly, body, arguments...)` (bindings_common.hpp), in the file
of its area ([[internals/Bindings & Dispatch|Bindings & Dispatch]]: element-wise math and linear
algebra in `bind_math.cpp`, reductions and scans in `bind_core.cpp`), and the Python function with its
docstring in `_internal/api/<area>.py`, exported from `__init__.py` (import and `__all__`), its
signature written in `__init__.pyi` (by hand: `gen_stub.py` writes only the classes).
`__init__.py` is a facade with a line limit (`test_regress_persistence_process.py`): only imports
and `__all__` there.

**7. The atlas:** one `Op(...)` line in `tests/atlas/atlas.py` with the NumPy reference
(here a NumPy loop over the same polynomial). It runs every dtype × structure × view cell, in RAM
and in a small file (see "What the atlas does not see" in §6).

A function with **no parameters** that NumPy has (`np.sinc`, `np.log` in a new base) is less
still: a `MathFn` enum value, a row in `kFns` (its name, zero, parity, conj: the catalogue of
math functions), its `real_fn` / `complex_fn` case, and its name in `ufuncs.py`'s `FUNCTIONS`.
The entry, binding and dtype rule are shared.

A **two-operand** NumPy function (`np.hypot`, `np.logaddexp`, `np.fmax`) has the same
catalogue: a `BinaryFn` value (`include/pycauset/math/BinaryFunctions.hpp`), a row in
`BinaryFunctions.cpp`'s `kFns` (its name, its dtype `Rule`, its `BinaryAlgebra`, the zip that
runs it), its case in the zip that runs it (e.g. `ZipFloatFunctions.cpp`), and its name in
`_internal/api/binary.py`'s `FUNCTIONS`. The entry (`binary_function`, which has the grid line),
binding, `out=` and NumPy ufunc hook are shared.

### Zip and reduce operations

- **Zip:** a functor `f(x, y)` (or of three values) with `accepts` (ZipFamily.hpp's header; the once-through loop walks
  the operands, STREAM_FAMILY.md), and `kPredicate` for a
  bool result (comparisons: ZipCompare.cpp), and its algebra (`structure::BinaryAlgebra`,
  StructureResolver.hpp): is f(0, 0) = 0, does a zero operand give 0, does f commute or
  anticommute, what does it do to signs and conjugates. The entry resolves the result dtype with
  `promotion::resolve`, then takes ZipEntry.hpp's steps: `runs_transposed` (the orientation
  rule), `result_class` (the class from the algebra) and `run` (the result created, the family
  run). `Bitwise.cpp` is the shortest pattern.
- **Reduce:** an accumulator (the contract is in StreamFamily.hpp's header: `values`,
  `repeat`, `merge`, ...). The family hands it spans of values, counts of a repeated value
  (bits, structural zeros: an O(n²/64) sum of a causal matrix) and mirrored halves: a span
  passed with a `Mirror` stands for its mirror too (Same, Negated, Conjugated, NegConjugated), so
  a symmetric-family operand is read over its stored half only. Say what the mirror does to your
  value (`kNegates`, `kConjugates`; a positional accumulator takes `at(k, step)` and keeps the
  first of equal values in any order); without it the family reads whole logical rows, a
  walk across the stored order that the read gate fails at 16.
  `SumOf` / `ExtremesOf` (`src/math/ReduceAccumulators.hpp`, kernels in `ReduceWhole.hpp`,
  along an axis `ReduceLines.hpp`, entries in `Reductions.cpp` and `ReductionsAxis.cpp`) are the pattern. Exact integer sums; float sums in
  fixed parts merged in order, so results do not depend on the thread count.
- **The once-through loop:** a step (StreamFamily.hpp's header). `Prefixes` over `Plus` / `Times`
  (`src/math/Scans.cpp`) is the pattern, and raises on an integer overflow; the result class (a
  triangle kept along its rows) is the family's, from the step's `zeros_stay`.

## 4. Dtypes

The result dtype comes from `promotion::resolve*` (core/PromotionResolver): NumPy's rule, with
PyCauset's documented differences ([[internals/DType System|DType System]]: bit counting,
integer results widened by value bounds instead of wrapping). A new rule goes there, not in
the operation (a running sum's or product's dtype: `resolve_accumulate`).

The compute dtype comes from `promotion::compute_dtype_for`: float16 computes in float32, as
NumPy does, and an integer result that fits uint8/16/32 computes in it. A functor is written once
over its compute type C. Anything that differs by type (is it complex? its real part type? NaN?
an order for complex numbers? a wider accumulator? an integer sum or product that must not wrap:
`add_checked` / `mul_checked`) is asked of `rules::Rules<C>`.

## 5. Structure rules

The class comes from the operation's algebra (map: `pattern::Algebra`; zip:
`structure::BinaryAlgebra`), never from a rule written for one operation. A structure
rule beyond that exists only when the *result* has a structure the algebra does not give
(triangular @ triangular is triangular), or when the structure changes the cost (diagonal @
diagonal is O(n)). Each rule covers every dtype, states when it applies (no window, square) and
otherwise falls through, and states any deviation from NumPy (skipping structural zeros differs
only where `0 * inf` would be nan). The structure comes from the operand's **class**, never from
a flag.

## 6. The gates (all must pass before the merge)

PRs merge when CI is green, so the column "CI" matters: a gate marked **local** is checked by
nobody unless the PR's author runs it and quotes the result in the PR description. **CI
(batch)** is checked on r2 every 5 merged PRs and on a PR labelled `full-ci`: a PR that
changes what such a gate measures (the read path, lazy evaluation) carries the label.

| Gate | CI | Command | Requirement |
|---|---|---|---|
| Correctness | CI (Linux) | `pytest tests/atlas` | 0 ✗ cells, no correct cell on the `generic` or `numpy` path outside `KNOWN_SLOW`, no regression against `documentation/dev/atlas/atlas.json.gz` |
| Reads | CI (batch, Linux): bool, int8, float64 at one engine thread, against the snapshot; **local**: every dtype | `python -m tests.atlas.reads [op ...]` | every O(n²) cell at ≤ 1.5 reads per stored page, or a `KNOWN` budget with its reason (`documentation/dev/atlas/READS.md`). CI fails a cell that passed in the committed snapshot (`reads.json.gz`) and now reads past 2.5, or one it can no longer measure; a PR that improves cells regenerates it, so the next PR is held to the new level |
| Memory | CI (Linux) | `pytest tests/scale/test_no_quadratic_ram.py`; `python tools/check_memory.py` (PR rules) | the operation's case added to the first; no memory figure read outside the budget |
| Speed | **local**; the batch benchmark every ~5 PRs | `python tools/speed_gate.py BASE_PYTHONPATH NEW_PYTHONPATH` (instructions per call under callgrind, single thread, repeatable to 0.01%; add the changed operation's cases to its list, bit matrices included); interleaved wall-clock timing for threaded and memory-bound cases; the NumPy ratio | no case above 1.02x of r2, and the speed rule against NumPy; anything called noise goes on the re-check list; the runs are committed to `benchmarks/db/` with the PR (BENCHMARKS.md, "The database") |
| Suites | CI: `pytest` (engine, blockmatrix); CI (batch): `PYCAUSET_LAZY=0 pytest tests/engine` | `pytest` (engine, blockmatrix) and `PYCAUSET_LAZY=0 pytest tests/engine` | pass |
| Routes | CI | `pytest tests/engine/test_operation_routes.py` | the operation has a row in `core/Operators.inc` that names its steps, and a case in the test; the call's work went through those shared routes, on all of the operand, or it computed nothing as its word says (`NoRead`, `Fill`, `Copy`, `Import`, `Export`, each measured). A row that says `Unrouted`, `Fill`, `Copy`, `Import` or `Export` waits for Bror's sign-off |
| Dispatch | CI | `python tools/check_dispatch.py` | no new dtype switch, class question (`dynamic_cast`, `cls::as`), type branch or family; and, per file (`tools/dispatch_ratchet.json`, it only goes down), no new `get_structure()` comparison, comparison with a named `DataType`, or named `cls::` question outside the shared layer |
| Shared layers | CI | `python tools/check_layers.py` | no new dtype rule, thread, cache or heap block of the routine's own beside its layer (`tools/bypass_ratchet.json`; `python tools/check_bypasses.py --list COUNT FILE` shows the places). Raising a count waits for Bror's sign-off |
| Shared layers, by the compiler | CI (the job `doors`) | `python tools/check_doors.py --build build/doors` (its header has the configure line) | no new single-element read, storage pointer, loop, reader, plan or budget question outside the layer that owns it (`tools/doors.json`; `--list KIND` shows the places, `--update` after a use is gone). Raising a count waits for Bror's sign-off |
| PR rules | CI | `python tools/check_pr_rules.py BASE HEAD` | benchmark runs added, never changed; a migration's net engine line delta not positive, any PR's at most +150 (else `net-positive-ok` and the reason in its description); an engine PR adding a file or more than 60 net lines changes a page under documentation/ (else `docs-unchanged`) |
| Lint, stub, docs | CI | `ruff check python tests benchmarks tools`; `python tools/check_dead_code.py`; `python tools/gen_stub.py --check` (in `test_typing.py`); `mkdocs build --strict` | pass |
| Regressions | CI | `tests/engine/test_regress_<subject>.py` | a test per bug fixed |
| Docs dogfooding | **once per release**, before it | a fresh agent builds one new thing from the documents alone ([[project/protocols/Docs Dogfooding]]) | every guess logged under "What the docs missed" in the PR and fixed there; an entry in `documentation/dev/DOGFOOD_LOG.md` |

### What the atlas does not see

The atlas is the correctness gate, but its cells are narrower than "every combination". Cover the
rest with engine tests, or say in the PR why it does not apply:
- **Files**: the `file` cells run the plain view only, on operands of a few KB, and never pass
  the memory. The **past-memory column** (`disk` cells, `tests/atlas/past_memory.py`, gate
  `tests/atlas/test_past_memory.py`) runs every cell again at 64 x 64, every view, with every
  object in a file, the budget's room 0 ([[docs/functions/pycauset.set_memory_limit.md|pycauset.set_memory_limit]] below what the process holds) and
  the explicit reads and writes forced on for files of any size. CI runs a subset (4 views, 4
  dtypes); the whole column is `python -m tests.atlas.past_memory` (about 620,000 cells). It
  still does not reach what needs real sizes: a second panel (64 MB, `ooc/Panels.hpp`), a
  second explicit-write stripe (8 MiB), a working memory past the 1 MiB floor (a plan's disk
  route). Those are `python -m tests.atlas.large --storage disk` and `tests/engine/test_out_of_core.py`.
  Explicit reads exist on Windows only: run the column there too.
- **Values**: random finite values. NaN, infinities, signed zeros and the extremes of a dtype
  are engine tests (`tools/extreme_sweep.py`, `tools/int_sweep.py` sweep them by hand).
- **Mixed operands**: mixed dtypes and mixed structures run only for the names listed in
  `enumerate_cells` (atlas.py). Add a new two-operand operation's name to both lists.
- **Warnings** are silenced while cells run: warning behaviour is an engine test
  (`tests/engine/test_warnings.py`).
- **The `written-out` path** (a whole-operand copy before the kernel) is reported in ATLAS.md, not
  failed: read your op's row.
- **Rounding per step**: the reference runs in the arithmetic dtype. A result whose every step is
  rounded to a narrow dtype (a float16 scan) needs its own
  reference in `_check` (atlas.py's `_scan_reference`, `_scan_defined`).
- **Speed on a narrow matrix**: the atlas checks the values of one column and one row; that they are
  not worked one row a call shows only in time. `python benchmarks/narrow.py` times every operation of the
  atlas's table on narrow shapes (the batch benchmark runs it), and a new operation never joins its list.
- **Speed of a new operation**: r2 has no base for it, so its speed gate is the NumPy ratio
  (`python -m tests.atlas.timing op ...`). That pass times only cells a *full*
  `python -m tests.atlas.report` run marked fast: run the full report first. Its report covers
  every op in the scratch `timing.json`; on a fresh clone that is only the ops just timed, so
  keep the committed TIMING.md (a full run's) and quote the recorded run in the PR.

## 7. Forbidden

- NumPy as a backend. NumPy is the oracle.
- Silent fallbacks (`try { fast } catch { slow }`). Errors surface.
- A loop per dtype or per class where a functor in a family works; a new family for one operation.
- `if constexpr` on a type outside the rulebook, the reader and dtype dispatch (CI counts them).
- `dynamic_cast`: a class question is asked through `core/ClassQuestions.hpp`, by the class's
  tag (structure, dtype, bit view), and a question a ladder of casts keeps asking gets a name there.
- A private copy of the view rule (`include/pycauset/math/ViewValue.hpp` is the one).
- `get_element_as_*` loops in kernels: read through the value reader or `read_rows`.
- Caching results outside the derived-value cache (`math/DerivedCache.hpp`); guesses
  (sampling, heuristics) deciding a value. Only the order layer's planner chooses a route by
  cost, because every route there gives the same answer.
- A loop or BLAS call that Ctrl-C cannot stop: loops run through `ParallelFor` (the families
  do), an item of a loop that can last calls `core::check_interrupt` inside, a BLAS call that can pass ~1 s goes in panels, a single LAPACK call through
  `cpu::blocking` (`include/pycauset/compute/cpu/WorkEstimate.hpp`).
- `warnings.warn(..., stacklevel=N)` in Python: use `_internal/warnings.warn(message, category)`.

## 8. Shared tools

| Need | Tool | Where |
|---|---|---|
| Read any operand's values in a compute type (every class, view, window, bits) | `values::Reader<C>` | `src/math/Values.hpp` |
| Logical rows (a block of whole rows, or columns [j0, j1) of each: a long row is read a part at a time) / the diagonal of any matrix into a buffer of any compute type | `read_rows`, `read_diagonal` | `math/ViewRead.hpp` |
| The value of one element through its view | `view_value(raw, factor, conj)` | `math/ViewValue.hpp` |
| An operand as plain dense of a dtype; the same with the view folded in | `convert(a, dtype)`, `write_out(a)` | `math/ScalarOps.hpp` |
| Dtype conversion keeping the class | `convert(a, dtype, Keep::Structure)` | `math/ScalarOps.hpp` |
| Value bounds of an integer operand; the dtype a range needs; the range a dtype holds | `int_range`, `bounded_int_dtype`, `dtype_range` | `math/ValueBounds.hpp` |
| What the rulebook says of a dtype held at run time (never a `switch (DataType)` of one's own): part widths, the integer dtype of a width, the float dtype holding an integer dtype, a storage-tier dtype's compute dtype, a scalar rounded as a dtype holds it | `rules::float_part_bits`, `int_bits`, `int_dtype`, `float_dtype`, `float_bits_holding`, `compute_dtype`, `held_as` | `math/DtypeRules.hpp` |
| A result dtype (never a rule of the op's own): several operands' common dtype (never a fold of `resolve`), the promoted dtype, a scalar's, power's, a float function's, a running sum's, NumPy's LAPACK dtype, the real or complex dtype of a dtype's values, NumPy's int8 loop for bool, a binary function's rule, a reduction's, the fixed ones (`kTruth` of a comparison, `kInt` of positions and counts); uint64 with a signed integer is `resolve_exact`'s int64 until the values decide (`ValueBounds.hpp`: `uint64_with_signed_dtype`; past 64 bits `exact_int_dtype`) | `promotion::common` (matrices with their values asked: ValueBounds.hpp), `resolve`, `resolve_scalar`, `resolve_number`, `resolve_power`, `resolve_float`, `resolve_accumulate`, `resolve_linalg`, `resolve_real`, `resolve_complex`, `resolve_int_loop`, `resolve_binary_fn`, `resolve_reduction`, `resolve_exact`; `uint64_with_signed` (Types.hpp) | `core/PromotionResolver.hpp` |
| Typed traversal of any class | `visit_matrix(m, f)` / `visit_dtype` | `core/DTypeDispatch.hpp` |
| Which class an operand is (never `dynamic_cast`): `cls::as<C>(m)` (a question, counted), `cls::expect<C>(m)` (the class the caller made or dispatched on; throws otherwise), and the named questions `bit_view`, `closure`, `lazy_closure`, `causal` (a causal matrix as the order layer reads it), `view_bits`, `plain_bits`, `stored_diagonal`, `data<T>`; `cls::with_view<V>(m, f)`: a view over bits as its typed class, whatever its cell type | `cls::` | `core/ClassQuestions.hpp` |
| A kernel that exists for a few dtypes only: `visit_dtype_in<Ts...>(dtype, f)` (whether `dtype` is one of them) | `visit_dtype_in` | `core/DTypeDispatch.hpp` |
| A vector as a 1 × n matrix | `as_row_matrix(v)` | `math/VectorOps.hpp` |
| Gathers, scatters, masks, index results (nonzero, argwhere, A[mask]) | `gather_rows`, `gather_dense`, `scatter_dense`, `index_positions`; what is selected: `Positions`, `MaskSelection`, `Targets` (`core/Targets.hpp`) | `math/Gather.hpp` |
| Bit helpers (64 bits at an offset, bytes from bits, 64 × 64 transposes) | `bits64_at`, `transpose_bits64`, ... (`math/RawRows.hpp`); `unpack_bits`, `pack_bytes`, `select_words` | `core/BitWords.hpp` |
| Scheduling a loop by its work (any loop of few heavy items: `ParallelFor` runs fewer than 32 items on the calling thread) | `ParallelBlocks(n, work_per_item, f)` | `core/ParallelUtils.hpp` |
| Writing a result's stored values (dense, packed, a vector) through the sink | `io::Stored` (`write` / `done`, typed: `rows<T>()`) | `include/pycauset/core/Stored.hpp` |

## 9. Performance notes

- A vector is one long row: the families split long rows into spans. A hand-written loop must
  too.
- Read operands where they are, through the reader; an operand-sized copy pays its page faults
  (8 MB: ~3 ms).
- Scratch buffers of a tile are `core::PoolScratch<T>` (the Windows heap returns pages of freed
  blocks of 128 KiB and more), and the plan of the loop that takes them states them (MEMORY_PLAN.md §3.8).
- An operand-sized work buffer is storage (a temporary matrix), so it is placed in RAM or on
  disk like any object ([[internals/Out of Core.md|Out of Core]]).

## Definition of done

- [ ] Semantics written down (the NumPy reference; any deviation documented).
- [ ] The family chosen by §2; a functor or accumulator, its algebra stated.
- [ ] Every row of §1b answered (in the PR description where nothing in CI checks it).
- [ ] §1c's checklist for any route of its own (reads, measurements, plan, claims).
- [ ] Atlas entry (and the mixed-pair lists for two operands); `pytest tests/atlas` and
      `python -m tests.atlas.reads <op>` (every dtype: CI runs three) pass.
- [ ] Engine tests for what the atlas does not see (§6): NaN / inf / extremes, past the memory, `out=`.
- [ ] Benchmarks in the PR: no case slower than r2, the speed rule against NumPy met, bit matrices included; the runs in `benchmarks/db/`.
- [ ] Suites pass in both lazy modes; `check_dispatch` passes.
- [ ] Docstring, then `python tools/gen_api_docs.py`; the signature in `__init__.pyi`; `CHANGELOG.md`;
      the guide of its area and, for a deviation, [[guides/Differences from NumPy|Differences from NumPy]];
      a changed class binding: `python tools/gen_stub.py`.

## See also

- `documentation/dev/design/OPERATOR_LAYER.md`: the design of the reader, the families and the rulebook
- [[project/protocols/Adding Types|Adding Types]]: new structures and dtypes
- [[internals/Order Layer|Order Layer]]: causal-set code
- [[internals/DType System|DType System]]: promotion, overflow, bit rules
