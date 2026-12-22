# Codebase Structure

Where things live and how a call flows through them.

## Rules that shape the layout

- **NumPy for causal sets.** Users call top-level functions and operators (`pc.matrix`,
  `pc.causal_matrix`, `A @ B`, `pc.solve`); storage, dtypes, structure and out-of-core
  execution happen behind them.
- **The engine computes.** Python validates, routes and wraps; every result comes from the
  C++ engine, never from NumPy (NumPy is the test oracle).
- **Pre-alpha:** no backwards compatibility; something removed is removed with its docs
  ([[project/protocols/Pre-alpha Policy|Pre-alpha Policy]]).

## Repository map

| Path | Contents |
|---|---|
| `python/pycauset/__init__.py` | the public facade: every `pc.*` name (re-exported from `_internal/api/`) |
| `python/pycauset/_internal/` | implementation modules behind the facade ([[internals/Python Internals]]) |
| `python/pycauset/causet.py`, `spacetime.py`, `synthetic.py`, `vis.py` | causal sets, the Minkowski diamond, synthetic orders, lightweight plots |
| `include/pycauset/`, `src/` | the C++ engine, one folder per subsystem (below) |
| `src/bindings.cpp`, `src/bindings/` | the pybind11 module `pycauset._pycauset`, one file per subsystem ([[internals/Bindings & Dispatch]]) |
| `tests/engine/` | the engine suite (NumPy oracle) |
| `tests/atlas/` | every op x dtype x structure x view against NumPy; timing harness |
| `tests/blockmatrix/` | block matrices |
| `tests/*.cpp` | C++ unit tests (gtest): ParallelUtils, MemoryGovernor, IOAccelerator, copy-on-write, the 128-bit integer |
| `benchmarks/` | speed scripts (`BENCHMARKS.md` at the root) |
| `demos/` | short runnable examples |
| `documentation/` | this site (mkdocs); `documentation/dev/` (not on the site): the R2 plan, the bug catalog, the R1 record, design records, the operation atlas and timing tables |
| `experimental/cuda`, `experimental/physics` | parked code: not imported, tested or documented with the package, and not built by default (`-DENABLE_CUDA=ON` stops CMake with an error, the CUDA code does not build; [[internals/Build System]]) |
| `tools/` | build and release scripts (`build.sh`, `build.ps1`, wheel repair and checks), the generators of the type stub and the function pages (`gen_stub.py`, `gen_api_docs.py`), the dead-code check, the Windows sampler |

### Engine subsystems

| Folder | Contents |
|---|---|
| `core/` | storage (`PersistentObject`, `MemoryMapper`, `MemoryGovernor`, the RAM `BufferPool`, `IOAccelerator`, `WriteBehind`, the read route `ReadRoute`, the stored-rows source `StoredRows` (its push form for the panel routines, its cursor for the scans: the only reads of a streamed operand), the memory budget and the plan at an operation's entry, `MemoryBudget` / `MemoryPlan`), `ObjectFactory`, `StructureResolver`, `PromotionResolver` and dtype dispatch, the kernel log (`DebugTrace`), `ParallelUtils`, Ctrl-C and progress (`LongRun`), process-wide switches (`ProcessState.cpp`) |
| `matrix/`, `vector/` | the structure classes: dense, triangular (bit-packed for `bool`), symmetric / antisymmetric, Hermitian / skew-Hermitian, diagonal, identity; dense and unit vectors |
| `math/` | entry functions of the operations (`LinearAlgebra.hpp`'s operations by family: `LinearAlgebra.cpp` the matrix products and deferred products, `MatVec` the matrix-vector, outer and block products, `VectorProducts` dot, cross and the norms, `Elementwise` the element-wise entry, their shared helpers in `LinearAlgebraShared.hpp`; `Decompositions`: solve, inverse, the factorizations; `Determinant`: determinant and log-determinant, `Reductions`, `Bitwise`, `Compare`, `ScalarOps`, `VectorOps`, `Conversions`, `CausalMatrix`: transitive reduction, chain ranks and a longest chain; `Gather`: the gathers and scatters of indexing, `A[idx]`, `A[mask]` and their assignments); `ValueBounds` (result dtypes from the operands' value ranges), `DerivedCache`; the value reader `Values.hpp`, the map family `MapFamily.hpp` and the zip family `ZipFamily.hpp` (`ZipArithmetic.cpp`: `+ - * /`), the reduce family `ReduceFamily.hpp`, the scan family `ScanFamily.hpp` (`Scans.cpp`: cumsum, cumprod) ([[internals/Architecture]]); the per-dtype units `Values*.cpp` ([[internals/Build System]]); `ViewRead` (typed reads of rows and diagonals), `RawRows.hpp` (bulk reads of stored values) and `ViewValue.hpp`, the one definition of view semantics |
| `compute/` | `cpu/` holds the kernels, free functions in `pycauset::cpu` ([[internals/Compute Architecture]]) |
| `causet/` | the sprinkler and the native Minkowski diamond |

## How a call flows: `C = A @ B`

1. `A @ B` reaches the binding's one matmul helper (`bind_matrix.cpp`); NumPy operands are
   imported first (`numpy_import.hpp`).
2. The engine entry function (`dispatch_matmul`) resolves the result's structure and dtype.
   A product it defers (dense float or complex operands, or the path count of a causal
   matrix, from 16 x 16 and 65,536 elements) returns at once with pending storage; steps 3
   and 4 then run at the first read of its elements, or never, when the reader works from
   the operands ([[internals/Architecture]], "Evaluation").
3. Otherwise it normalises views (they are read in place, not copied) and allocates the
   result through `ObjectFactory` (RAM or file-backed, as the memory budget decides).
4. It calls the kernel (`pycauset::cpu`, src/compute/cpu), which runs on the operands'
   storage (RAM or mapped file).
5. The result returns as the Python object of its structure class.

The procedure for adding or changing an operation is
[[project/protocols/Adding Operations|Adding Operations]]; for a structure or dtype,
[[project/protocols/Adding Types|Adding Types]].

## Where new code goes

- **User-facing function:** the entry in `_internal/api/` (re-exported by `__init__.py`)
  delegating to `_internal/` and the engine; a page under `documentation/docs/`, a guide section if it changes a workflow;
  tests in `tests/engine/` and an atlas entry for an operation.
- **Engine operation or kernel:** `src/math/` (entry) and `src/compute/cpu/` (kernel), per
  the protocol; docs under `documentation/internals/`.
- **Binding:** the subsystem's `src/bindings/bind_*.cpp`.
