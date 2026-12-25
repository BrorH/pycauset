# Architecture

The map of the moving parts: what each owns and how a call travels from Python to the
bytes and back. Whoever changes a subsystem's responsibilities or wiring updates this page
in the same commit. Deeper pages: [[internals/Compute Architecture|Compute Architecture]],
[[internals/Memory and Data|Memory and Data]], [[internals/Out of Core|Out of Core]],
[[internals/DType System|DType System]]; the file map is [[internals/Codebase Structure|Codebase Structure]].

## The stack

```
 user code     pc.matrix(...), A @ B, pc.solve(A, b), st.sprinkle(n), pc.save(...)
 ──────────────────────────────────────────────────────────────────────────────────
 Python        __init__.py (facade) -> _internal/api/ (public functions) -> _internal/
               (glue, persistence, block matrices); causet.py, spacetime.py, ... on top
 ──────────────────────────────────────────────────────────────────────────────────
 bindings      src/bindings.cpp + src/bindings/*.cpp  ->  pycauset._pycauset
 ──────────────────────────────────────────────────────────────────────────────────
 C++ engine    structure classes        include/pycauset/{matrix,vector}
 (linked into  operation entries        src/math (dtype and class rules)
  _pycauset)   dispatch and kernels     src/compute/cpu: the kernels (cpu::)
               order layer              src/order: relations (stored bits, points) -> families
               storage                  PersistentObject, MemoryMapper, MemoryGovernor,
                                        MemoryBudget (the one memory figure)
               causal sets              src/causet: sprinkler, Minkowski diamond
                                        (being replaced by the order layer, below)
 ──────────────────────────────────────────────────────────────────────────────────
 libraries     scipy-openblas64 (OpenBLAS + LAPACKE, ILP64, pinned; compute/cpu/Blas.hpp),
               Eigen 3.4 (header-only, single-threaded), Spectra 1.0.1
               (restarted Krylov eigensolvers), pybind11
```

## Object model

Every matrix and vector is a `PersistentObject`: it owns its bytes through a shared
`MemoryMapper` (RAM or a memory-mapped file) and carries **view metadata**: a complex
scale, transposition, conjugation and, for windows, row / column offsets into a larger
storage. Transposing, conjugating, scaling and slicing change only metadata (O(1)).

The class is the structure: `DenseMatrix`, `TriangularMatrix` (strictly upper or with a
diagonal; bit-packed for `bool`: the causal matrix), `SymmetricMatrix`,
`AntiSymmetricMatrix`, `HermitianMatrix`, `SkewHermitianMatrix` (packed upper triangle),
`DiagonalMatrix`, `IdentityMatrix` (no storage), `DenseVector`. One Python
class per structure, each for all 14 dtypes (`DataType` and `Structure` in
`core/Types.hpp`). There is no flag or assertion store: what an operation may exploit is
what the class guarantees. A class is named by its tag, (structure, dtype) and whether it is a
view over a causal matrix's bits (`MatrixBase::as_bit_view`): one class per tag, so code asks
which class it holds through `core/ClassQuestions.hpp` (`cls::as`, `cls::expect` and the named
questions), never by RTTI; `visit_matrix` (`core/DTypeDispatch.hpp`) dispatches on the tag too.

**Views are values.** Storage is shared copy-on-write: the first write to an object whose
storage another object (or a loaded snapshot file) shares gives the writer its own copy
(`ensure_unique`). A write never shows through to another object, unlike NumPy's views.

**One promotion table:** `core/PromotionResolver` decides every result dtype (`resolve`,
`resolve_scalar`, `resolve_power`, `resolve_float`) and the dtype a loop computes in
(`compute_dtype_for`); operations do not pick dtypes themselves (value bounds may only widen an
integer result).

**One definition of view semantics:** `include/pycauset/math/ViewValue.hpp` (how scale,
transposition and conjugation combine with a stored element). Every reader uses it;
The value reader, `src/math/Values.hpp`, gives a kernel an operand's logical values in
its compute type a row segment at a time (the storage itself where it already is that segment),
or a region in stored-order pieces from the access planner (`include/pycauset/math/Access.hpp`:
the one place that knows where packed and transposed storage keeps a logical element and in
which order a region is read; design `documentation/dev/design/ACCESS_PLANNER.md`);
a family's row loop runs as a band walk (`values::walk_bands`): past the memory each band of
an operand's stored rows is read by the stored-rows source on the explicit route and held, and
the reader serves its rows from there, not from the mapping (design
`documentation/dev/design/ONE_READ_PATH.md`; measured by the I/O column, `IO_LEDGER.md`);
the map family (`src/math/MapFamily.hpp`: element-wise math, the bool tests (written as words
where the result is bit-packed), powers, every `A op s` and the conversions a scalar op makes) and the zip family (`src/math/ZipFamily.hpp`: `+ - * /`, `// % fmod << >> **`
(`src/math/BinaryFunctions.cpp`), the six comparisons and `& | ^ ~` between two matrices or a matrix and a scalar, broadcasting; causal bits and the
views over them read as two values picked by a bit, a comparison's bool result written as
words; `zip::nary` the same pieces over N operands: `where`, `clip` with matrix bounds in
`src/math/Select.cpp`) and the reduce family (`src/math/ReduceFamily.hpp`: `sum`, `prod`, `min` / `max`, `any` / `all`,
`count_nonzero`, `var` / `std`, `argmax` / `argmin`, the nan forms; the reduction an
accumulator, a symmetric operand read over its upper half; along an axis `each_row` and
`each_column`, one accumulator a line) and the scan family (`src/math/ScanFamily.hpp`: `cumsum`,
`cumprod` and their nan forms; a step along each line, every prefix written through the families'
sink, SCAN_FAMILY.md) run on it, and the
rule's span forms there are the ones `ViewRead` uses. `ViewRead` (`read_rows`, `read_diagonal`)
reads whole rows or a diagonal of any matrix into a buffer of any compute type; it is compiled
with the reader, in the `Values*.cpp` units. Underneath, `math/RawRows.hpp`
copies rows of stored values out of dense (windows, transposes), triangular,
symmetric-family and diagonal storage in bulk (no per-element `get`; what lies across the stored
order, a transpose or the symmetric family's lower half, by the access planner's pieces,
`planned_rows`); the view rule is then
applied per element. Whole-matrix kernels (`convert`, element-wise row loads, sums) read
through it.

## Evaluation: eager results, lazy where it pays

Results are computed when the operation runs, except where a lazy form is smaller or cheaper
and never wrong (the user's view: [[guides/Lazy Evaluation|Lazy Evaluation]]; design:
`documentation/dev/design/LAZY.md`):

- **Views** (O(1)): a factor (`k * A`, `-A`), transposition, conjugation and slices share
  `A`'s storage and are read by the view rule.
- **Bit views of a causal matrix:** `C + C.T` and `C - C.T` are a `BitClosureMatrix` reading
  `C`'s bits (`BitClosure<int8_t>`, int16 / int32 when an integer factor widens it,
  `BitClosure<double>` for a real scalar times or divided by one, whose two cell values are
  the eager result's; symmetric / antisymmetric structure), and `k * C` is a
  `BitScaledMatrix<T>` (int8 / int16 / int32 by k's value bounds, or float64; triangular).
  Both are `BitView`s (materialization, the derived-cache key); matrix-vector products and
  eigensolvers use the bits directly, anything else writes the result out first.
- **Deferred products** (`plan_lazy_product`, `lazy_product` in `LinearAlgebra.cpp`): `A @ B`
  of dense float32 / float64 / complex64 / complex128 matrices, and the path count `C @ C` of
  a causal matrix, from 16 x 16 and 65,536 elements, return at once an
  object of the eager result's class and dtype whose storage is pending
  (`MemoryMapper::pending`: a producer and a `ProductRecipe` holding the operands). The first
  read of its elements runs the eager product once. Matrix-vector products, `sum` and `trace`
  read the recipe instead (`A (B x)`, `(1^T A)(B 1)`, `sum(A * B^T)`), and a pending product times a narrow
  operand is reordered when that costs fewer multiply-adds (`reordered_product`). `diagonal`
  reads row i of A against column i of B (`pending_product_diagonal`: `sum(A[rows] * B^T[cols],
  axis=1)` by bands, tier A as `trace`); a step-1 window or an element (its first reads) is computed
  from its operands, the product left pending (`pending_product_window`, `pending_product_element`):
  integers from those rows of A and columns of B, floats from the blocks of the eager product's
  grid (`ooc::gemm_grid`) the window touches, each block the same BLAS call as in the whole
  product, so the values are its own bit for bit. Recipes nest to depth 8; deeper trees are computed.
- **Deferred element-wise results** (`lazy_zip` in `Elementwise.cpp`, `lazy_abs` in
  `ElementwiseMath.cpp`, `lazy_cast` in `Conversions.cpp`; MEMORY_PLAN.md step 10): `A + B`,
  `A - B`, `A * B` of two whole operands of one class (dense, triangles, the symmetric family),
  float / complex, or integer and bool by the value bounds (a causal `C + 2 * C`), `abs(A)` of
  float32 / float64, and `A.astype(dt)` of a plain one into a float32 / float64 / complex dtype
  (`convert` with the class kept), from the same size, return the eager class over pending storage with an `ElementwiseRecipe`; not
  while a destination is open (`A += B`). Both deferred kinds share `pending_result`
  (`LinearAlgebraShared.hpp`: the producer and its check against the plan). Where the operands
  share the result's storage (`elementwise_rows`: plain whole operands of its layout, of its
  dtype or one it holds exactly (a cast's: any it reads), stored or such a result themselves) a routine reading the
  storage by panels takes each panel's bytes from `make_rows` instead: the dense panel product
  (`cpu::rows_gemv`), the packed kernel (`packed_t`) and the reduce family (`reduce::run_rows`),
  each the eager result's values bit for bit, each operand read once and nothing written. A sum
  whose operands do not share it is read term by term by a matrix-vector product (`A x + B x`,
  each on its own route: a relation's from the order layer); axis sums go through it.

The engine's switch is `lazy_enabled()` (`pc._native._set_lazy(False)` turns the bit views,
the deferred products and integer factor views off; float factor views, transposes,
conjugation and slices stay). The test suites run
both ways: `tests/conftest.py` reads the environment variable `PYCAUSET_LAZY` and sets the
switch; the engine itself does not read it.

## An operation, end to end: `A @ B`

1. **Binding** (`bind_matrix.cpp`): one matmul helper for every spelling (`A @ B`,
   `pc.matmul`, NumPy operands, vectors); NumPy arrays are imported first
   (`numpy_import.hpp`).
2. **Entry function** (`src/math`; for the product `dispatch_matmul`): a product the planner
   defers (above) returns here with pending storage, and steps 3-4 run at the first read of
   its elements. Otherwise it resolves the result dtype (`promotion::resolve`; a scalar
   operand takes part as an operand of one dtype, DType System §9) and structure
   (`StructureResolver`), normalises the operands (views read in place), and allocates the
   result through `ObjectFactory` (RAM or file: `PersistentObject::initialize_storage`). Under
   `A += x` or `out=` (python `_internal/api/inplace.py`) the call has a destination
   (`core/Destination.hpp`): the element-wise families' result is the destination's own storage
   when its class, dtype and shape are the result's, and otherwise the destination takes the
   result's storage. A product's dense kernel result is one too (its operand copies never are:
   `Destination::Aside`), and so is a pending product's payload section when `save` computes it
   into its file (530); a lazy result computed inside another call is never that call's, nor
   is an operand's preparation (its cast or written-out view: `convert_operand`; a logical
   function's truth values). A packed bool result is written word for word into the destination
   only when every operand is bits in the result's own layout.
3. **Kernel call:** the entry function calls the kernel (`cpu::matmul`, `cpu::eigh`, ...), which
   runs on the operands' storage (mapped files out of core: the OS pages; [[internals/Out of Core|Out of Core]]).
4. **Kernel** (`src/compute/cpu`): BLAS for float / complex, exact integer paths, popcount
   for bits, structure-specific loops; the questions about a relation's bits (products with
   vectors, counts, chain ranks, links) are the order layer's families (`src/order`: a
   relation hands out row blocks of its bits, a family consumes them, whatever stores them;
   `documentation/internals/Order Layer.md`); it records its tag in the kernel log
   (`DebugTrace`), which `pc.last_io_trace` and the atlas read. A causal matrix of stored
   points (`st.sprinkle`) is a `TriangularMatrix<bool>` whose storage is pending over the
   relation (`order/RelationMatrix.hpp`): the order layer's entries ask `order::relation_of`
   and answer from the points; any other reader of the storage builds the bits once. A set is
   edited through its source only (`PersistentObject::WritePolicy`): a matrix set's `c.C`
   (each element write checked by `order::edit_violation`), a sprinkled set's coordinates
   (`causet.Coordinates`; the new points' matrix is `order::moved_matrix`, which rewrites only
   the moved rows and columns of built bits).
5. **Result:** the Python object of its structure class.

A call over 2^18 operand elements runs on a worker thread while the calling thread watches it
(`core/LongRun.hpp`: `run_watched`): it polls Ctrl-C, sets the stop flag that loops
(`ParallelFor` pieces) and panelled BLAS calls read, and draws the progress line after 5 s,
named by the outermost `core::OperationName` (`_internal/operation_names.py` names every public
function). A single LAPACK routine runs whole; `compute/cpu/WorkEstimate` estimates its time
from per-routine factors it learns from each call ([[internals/Out of Core|Out of Core]],
"Ctrl-C and progress").

The procedure for adding or changing an operation is
[[project/protocols/Adding Operations|Adding Operations]].

## Causal sets: the order layer

A causal set's order is a **relation** on elements in natural labelling, held by one
**representation** (embedded points in a space, stored bits, or edges). Every representation
produces **tiles** of the relation's bits, and every question (products, counts, chains and
layers, links, intervals) is one **family** kernel that consumes tiles, computing exactly so that
its answer is the same whichever route ran. A planner picks the route by cost, announced and
overridable; `c.C` is a read-only matrix view whose products go to the families and whose other
operations materialise stored bits. Dtypes reach the layer only at its edge (result dtype from
the engine's rules, inputs lifted into a compute domain, results lowered once). The design and
the procedure for changes: [[internals/Order Layer|Order Layer]]. Until a part is built,
the code it replaces runs: a `CausalSet` is a bit `TriangularMatrix` (below).

## Storage

A new object lives in RAM while it fits the memory budget (`core::Plan::place`, the one
placement call: the operation's plan, carried into the pool's workers, then `budget::place_in_ram`): the `MemoryGovernor`'s free-memory figure less the reserve and the
working memory running calls have claimed, and at most the memory limit (`pc.set_memory_limit`)
less the process's private memory. Otherwise it goes to a temporary file in the backing
directory; objects below 1 MiB always stay in RAM. Under `pc.set_memory_limit` the limit counts the
whole process (Python, NumPy and every library, not only PyCauset's data); a refusal says so, and how
much of the process is PyCauset's storage and scratch (`budget::refuse`; the pool's handed-out
bytes, `pool_in_use`) and how much other libraries'. `storage="disk"` and `max_in_ram_bytes` are
a per-thread placement request (`budget::set_thread_request`). Code outside core/ never reads
the free memory itself, it asks the budget whether something fits or claims its working memory for
the call (`tools/check_memory.py`; the plan: documentation/dev/design/MEMORY_PLAN.md). Objects are never moved to disk after they are made (kernels
hold raw pointers into their storage, F-120). A temporary file goes with its storage's last
owner (views share the storage). `pc.save` writes a single-file `.pycauset` container
(header slots, payload, typed metadata: [[internals/PyCauset Container Format|Container Format]]);
`pc.load` memory-maps the payload copy-on-write, so the file is never modified.

## Python layer

`__init__.py` is the facade: it sets the OpenBLAS environment before the engine loads, then
re-exports the public functions, the classes, the dtype tokens and `__all__`; every other
native name, underscored ones included (`pc._debug_last_kernel_trace`), reaches users through
its `__getattr__`. The functions live in
`_internal/api/` (thin: the array-like rule `ops._import_operand`, argument checks, then the
engine), by area: `settings.py` (backing directory, memory limit and reserve, IO traces), `construct.py`
(constructors), the operations by family (`arithmetic.py`: products, element-wise and bitwise;
`reductions.py`: max, min, sum, norm, trace and the reduction methods; `linalg.py`; `eigen.py`),
`shapes.py` (reshape, ravel, triu / tril, eye, arange, flips: copies through the row reader,
`math/Gather.hpp`; concatenate / stack / block: `BlockMatrix` grids of the operands),
`io.py` (files and NumPy), `plots.py`, and `methods.py`, whose `install()` patches the native classes at import: `__array__` through the
export guard, `__array_ufunc__` (NumPy's ufuncs on a PyCauset operand run PyCauset's own function: `ufuncs.array_ufunc`), pickling, `.dtype` as a `DType`, `save` and the
ndarray-style methods. `_internal/context.py` loads the native module and builds the shared
objects (the IO observer, `io_observer`, which the ops layer reads at each call); `_internal/debug.py` reads `pc.debug_mode` at
each call. `repr` / `str` come from `_internal/formatting.py`; `_internal/warnings.py` holds the warning
categories and `warn`, which attributes a warning to the user's line. `_internal/ops.py` holds the
linear-algebra glue, `persistence.py` save and load, `stored.py` the stored form of a matrix or vector
(one record that save, its sections, block-matrix leaves and pickle all write and read back), `container.py` the
`.pycauset` format (block matrices are the engine class `BlockMatrix`, their grid
ops in `math/BlockOps.cpp`: [[internals/Block Matrices|Block Matrices]]). The causal-set layer (`CausalSet`, the
Minkowski diamond, synthetic orders, plots) is built on the engine: a `CausalSet` is a bit
`TriangularMatrix` plus its spacetime and seed (the order layer replaces this; see above).

## Verification

NumPy is the oracle, never a backend. `tests/atlas` enumerates every operation x dtype x
structure x view x storage against NumPy (`documentation/dev/atlas/ATLAS.md`), and its read gate
(`tests/atlas/reads.py`, `core/ReadGate.hpp`) counts how many times each O(n^2) cell reads its operands'
storage through a small window of pages, in RAM (`documentation/dev/atlas/READS.md`); `tests/engine` holds
the subject suites and the regression tests of fixed bugs; the code in README.md, the guides
and the API pages (`documentation/docs/`) runs (`test_doc_snippets.py`).
