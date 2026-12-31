# Runtime and verification

Chapter of the [[internals/Architecture|engine map]]. What runs the engine and what checks it. Runtime: the one thread pool and its six loop
helpers, the other threads of the process, OpenBLAS's pool and the BLAS turn, long calls (Ctrl-C,
progress, blocking steps), the kernel traces and counters, run-time instruction-set dispatch.
Verification: the atlas (every operation x dtype x structure x view x storage against NumPy), its
past-memory column and read gate, the test suites, the gates and tools, the workflows that run
them, and the build.

## Charts and components

### Threads, long calls and BLAS

```mermaid
sequenceDiagram
    participant PY as "Python thread"
    participant BD as "binding: without_gil"
    participant LR as "LongRun: run_watched (same thread)"
    participant EN as "entry + core::Plan"
    participant PF as "ParallelFor / parallel_for_chunks"
    participant WK as "pool workers (hardware_concurrency)"
    participant WB as "write-behind thread"
    participant ST as "blocking-step thread"
    participant OB as "OpenBLAS pool (blas_threads)"
    PY->>BD: "pc.op(...) under _operation_enter(name)"
    BD->>BD: "size by elements or work; views of the operands"
    BD->>BD: "below 2^14 / 2^18: keep GIL, call directly"
    BD->>BD: "release GIL; BlasTurn if Cubic and work at least 2^24"
    BD->>LR: "from 2^18 elements: run_watched"
    LR->>EN: "work() on this thread; t_op set"
    EN->>EN: "core::Plan made (governing state)"
    EN->>PF: "loop of n items"
    PF->>WK: "post threads-1 tasks; Shared carries the plan"
    WK->>WK: "Plan::OnWorker; chunks of n/(16 threads), pieces double under 10 ms"
    PF->>PF: "caller takes chunks too; check_interrupt after each piece"
    PF->>WB: "write_behind_throttled? wait before each claim"
    PF->>LR: "tick: fraction, every 100 ms poll Python (GIL), stop flag"
    WK-->>PF: "workers leave at next piece when the loop failed"
    EN->>ST: "cpu::blocking(Work, work, f): estimate at least 0.5 s"
    ST->>ST: "carries plan, trace state, placement request, name"
    ST->>OB: "one LAPACK call (BlasCall busy flag)"
    LR->>LR: "caller watches every 100 ms: Ctrl-C notice, bar"
    ST-->>EN: "result or exception; then interrupted if stopped"
    EN->>OB: "large gemm in row panels (gemm_watched), tick per panel"
    LR-->>BD: "interrupted becomes KeyboardInterrupt"
    BD-->>PY: "result; GIL back; turn released"
```

### Gates: which layer, when

```mermaid
flowchart LR
    subgraph PR["every PR push (ci.yml per-PR tier, pr-rules.yml)"]
        lint["ruff + check_dead_code"]
        disp["check_dispatch: dtype switches, class questions, packed offsets, families"]
        mem["check_memory: figures, raw I/O"]
        doors["check_doors: the compiler's list of every way around a layer"]
        emap["check_engine_map: every file named, wiring per layer"]
        prr["check_pr_rules: growth, docs with code, benchmark db"]
        cat["catalog.py check"]
        mk["mkdocs --strict"]
        suite["pytest tests/engine + tests/blockmatrix, not timed (Linux, Windows)"]
        isa["check_isa (Linux build)"]
        atlas["atlas ram + file, past-memory subset"]
        quad["test_no_quadratic_ram"]
    end
    subgraph FULL["batch on r2 every 5 PRs, or a full-ci PR"]
        rg["read gate: bool, int8, float64, sides + 37"]
        lazy0["PYCAUSET_LAZY=0 engine suite"]
        cpp["10 gtest binaries, Linux + Windows"]
        par["parity.py report"]
        asan["ASan + UBSan suite, 2 threads (batch only)"]
        sg["speed_gate instruction counts (batch only)"]
        wall["parity, causal, bit_products, massive (recorded)"]
    end
    subgraph NIGHT["nightly (fuzz.yml)"]
        fz["fuzz + expr fuzz"]
        lp["linalg_proof --quick"]
        tm["timed tests"]
    end
    subgraph LOCAL["local only"]
        rgfull["read gate, 8 dtypes"]
        large["atlas.large n = 1030 / 386"]
        pm["past-memory full column"]
        stress["tests/stress, tests/scale, fuzz pytest files"]
        style["check_docs_style"]
    end
    disp --> L1["dtype-dispatch, class-questions, access-planner, families"]
    mem --> L2["memory-budget, core-plan, stored-rows, sink"]
    emap --> L3["the map"]
    atlas --> L4["promotion, structure-algebra, families, value-reader"]
    rg --> L5["access-planner, stored-rows (pass counts)"]
    lazy0 --> L6["lazy-recipes"]
    quad --> L2
    isa --> L7["ISA dispatch copies"]
    suite --> L8["long-run (test_long_runs, test_gil_audit), blas turns"]
    cpp --> L9["thread-pool, stored-rows, sink, range-writer, memory-governor"]
    asan --> L10["memory safety, UB, pool loops"]
```

### Components

| component | files | owns or decides | key entry points | who calls it | what it calls | deeper doc |
|---|---|---|---|---|---|---|
| Thread pool | `core/ParallelUtils.hpp/.cpp` | one pool per process (rebuilt after fork), `hardware_concurrency` workers, the budget count, 200 us spin | `ThreadPool::instance`, `set_num_threads`, `get_num_threads`, `on_worker_thread` | the loop helpers only | `std::thread` | `Build System.md` ("A parallel loop compiled once") |
| Loop helpers | `core/ParallelUtils.hpp` | inline or pooled, block sizes (32 items, 2^17 steps, 2^14 block), copy split | `ParallelFor`, `ParallelForRange`, `ParallelForFew`, `ParallelBlocks`, `ParallelBlockMap`, `ParallelCopy` | about 60 engine files | `parallel_for_chunks` | this page |
| Chunk scheduler | `src/core/ParallelUtils.cpp` | chunk size, piece doubling, error propagation, carrying the plan | `detail::parallel_for_chunks`, `on_this_thread`, `run_chunks`, `pool_loops` | the helpers | `LoopProgress`, `LoopOnWorker`, `check_interrupt`, `write_behind_wait`, `Plan::OnWorker` | this page |
| Long calls | `core/LongRun.hpp/.cpp` | Ctrl-C (100 ms poll), stop flag, progress line from 5 s, blocking steps, phases | `run_watched`, `run_step_watched`, `check_interrupt`, `LoopProgress`, `LoopOnWorker`, `OwnProgress`, `OperationName`, `OperationPhase`, `begin_blocking_step` | bindings (`without_gil`), `cpu::blocking`, kernels | the bindings' poll / report / notice hooks, `write_behind_wait`, `Plan::OnWorker`, `debug_trace::use_state` | `Out of Core.md` "Ctrl-C and progress" |
| Binding adapter | `src/bindings/bindings_common.hpp` | GIL release thresholds (2^14, 2^18), the operands' views, `kCubic` sizing, the turn | `without_gil`, `watched`, `own`, `GilKept` | every `bind_*.cpp` but `bind_block`, `bind_causet` | `run_watched`, `BlasTurn` | `Bindings & Dispatch.md` |
| Python hooks | `src/bindings.cpp` | the stderr line, signal poll, GIL audit, lazy runner, operation names | `python_interrupt_pending`, `python_progress`, `write_stderr`, `_operation_enter` | LongRun, DebugTrace, `operation_names.py` | Python C API | [[internals/engine-map/Python package|Python package]] |
| Work estimate | `compute/cpu/WorkEstimate.hpp/.cpp` | seconds of one LAPACK call (12 kinds), learned factors, the dgemm rate probe | `cpu::blocking`, `blocking_step`, `estimate_seconds`, `learn` | `CpuLinalg`, `CpuMatrixFunctions`, `LuFactor.hpp`, `SlabLu` | `run_watched`, `run_step_watched`, `begin_blocking_step`, `cblas_dgemm` | `Compute Architecture.md` |
| BLAS wrappers | `compute/cpu/Blas.hpp`, `BlasFunctions.def` | the 118 ILP64 symbols, typed overloads, workspace queries | `blas::gemm`, `getrf`, ..., `gesdd_workspace`, `BlasCall` | every BLAS / LAPACK user | scipy-openblas64 | `ONE_OPENBLAS.md` |
| BLAS process state | `compute/cpu/BlasGuard.cpp`, `BlasSpin.cpp` | OpenBLAS's count, the turn, fork and exit waits, spin of every OpenBLAS | `set_num_threads`, `init_thread_budget`, `BlasTurn`, `install_blas_guard`, `limit_blas_spin`, `blas_spin` | module init, `without_gil`, `_blas_info` | `openblas_set_num_threads`, `pthread_atfork`, `dl_iterate_phdr` | `Compute Architecture.md` |
| Kernel and IO traces | `core/DebugTrace.hpp/.cpp` | per-thread last kernel, nested log, last I/O hint, the event sink | `set_last`, `log_only`, `start_log`, `stop_log`, `set_last_io`, `event`, `use_state` | 27 kernel files, core I/O, order layer | the event sink (stderr) | `Testing & Benchmarks.md` |
| Access counter | `core/AccessCounter.hpp`, `src/core/ProcessState.cpp` | counts virtual per-element calls | `access_counter::hit` | `MatrixBase.hpp`, `VectorBase.hpp` | none | `ATLAS.md` |
| Read gate | `core/ReadGate.hpp/.cpp` | page faults through a FIFO window over RAM operands | `read_gate::start`, `stop`, `covers` | `tests/atlas/reads.py` via `bind_diagnostics.cpp`; `Plan::of` | mprotect / VirtualProtect | `ACCESS_PLANNER.md` §2 |
| ISA dispatch | `compute/cpu/CpuKernelsCommon.hpp`, `Popcount.hpp/.cpp`, the `target` copies | which copy runs on this CPU | `cpu_has_avx2`, `cpu_has_avx512_vpopcntdq`, `cpu_has_popcnt`, `cpu_has_avx2_f16c`, `popcount_words` | bit kernels, zip family, min / max, half matvec, order products, spacetimes | CPUID | `Compute Architecture.md` |
| Atlas | `tests/atlas/atlas.py`, `test_atlas.py`, `report.py`, `cell.py`, `large.py` | op x dtype x structure x view x storage against NumPy; path class | `enumerate_cells`, `run_cell`, `classify` | CI test job, local | `_debug_kernel_log_*`, `_debug_access_count_*`, `export_guard` | `documentation/dev/design/ATLAS.md` |
| Past-memory column | `tests/atlas/past_memory.py`, `test_past_memory.py` | the same cells past an 8 MiB limit, explicit routes forced | `past_memory()`, `P.check` | CI atlas step (subset) | the budget and I/O switches | `Adding Operations.md` §6 |
| Read gate harness | `tests/atlas/reads.py` | pages read per page stored, budgets, the snapshot | `cells`, `--against`, `--merge` | CI full tier | `ReadGate` | `READS.md`, `ACCESS_PLANNER.md` |
| Timing | `tests/atlas/timing.py` | speed against NumPy per fast cell; records to the database | `main`, `pairs` | by hand | `benchdb.Run` | `TIMING.md` |
| Test fixtures | `tests/conftest.py`, `tests/engine/conftest.py` | `PYCAUSET_LAZY`, `timed`, `--shard`, isolated storage, room pinning | `eager`, `pinned_room`, `requires_lazy` | every suite | `pc._native._set_*` | `Testing & Benchmarks.md` |
| Benchmark database | `benchmarks/benchdb.py`, `benchmarks/db/` (19 machines, 2,246 runs), `benchmarks/guard.py` | append-only runs, the machine guard | `Run`, `latest`, `compare` | every benchmark script, `timing.py`, `speed_gate.py` | the guard process | `BENCHMARKS.md` |
| Gates (tools) | `tools/check_*.py`, `catalog.py`, `speed_gate.py`, `pytest_shards.py`, `gen_stub.py`, `gen_api_docs.py` | the rules a tree or a diff shows | each script's `main` | `ci.yml`, `pr-rules.yml`, `batch-bench.yml`, tests | git, objdump, callgrind, skylos | `tools/README.md` |
| Build | `CMakeLists.txt`, `cmake/module_exports.map`, `tools/build.sh`, `tools/build.ps1`, `tools/build_profile.py` | one object library, one module, flags, dependencies, gtest targets | `pycauset_core`, `_pycauset`, `BUILD_TESTS`, `PYCAUSET_WERROR` | pip (scikit-build-core), `build.sh`, CI | compilers | `Build System.md` |

## How it works

### Threads and the pool

- **The pool's size is fixed at first use and is not the thread budget.** `ThreadPool::instance()`
  builds `new ThreadPool()` (`src/core/ParallelUtils.cpp:163`), whose default argument is
  `std::thread::hardware_concurrency()` (`include/pycauset/core/ParallelUtils.hpp:55`): every logical
  CPU of the host, not the affinity mask and not `OPENBLAS_NUM_THREADS`. The budget
  (`ThreadPool::global_num_threads`, default `env_threads()` else `affinity_cpus()`,
  `src/core/ParallelUtils.cpp:35-63`) only says how many tasks a loop posts (`num_threads - 1`,
  `src/core/ParallelUtils.cpp:378`). `pc.set_num_threads(n)` changes that count and OpenBLAS's, never
  the number of pool workers. In a container whose affinity mask is smaller than the host, the pool
  holds more (idle) workers than the process may run on.
- **One pool per process, rebuilt in a fork's child**: the pool records the pid that built it and a
  child builds a new one, abandoning the parent's (`src/core/ParallelUtils.cpp:150-168`). The pool is
  never destroyed.
- **Idle workers spin 200 us before sleeping** (`kIdleSpin`, `src/core/ParallelUtils.cpp:184`,
  loop at `:197-203`), and the calling thread of a loop busy-waits (`std::this_thread::yield()`) for
  the chunks still in flight (`src/core/ParallelUtils.cpp:384-398`).
- **No other module touches the pool directly.** `ThreadPool::instance`, `enqueue` and `post` are used
  only inside `ParallelUtils.hpp/.cpp` (grep): every parallel loop goes through one of six helpers.
  The helpers and their users:

  | helper | rule | files using it |
  |---|---|---|
  | `ParallelFor(start, end, f)` (`ParallelUtils.hpp:149-171`) | inline below `max(threads, 32)` items or on a worker; else `parallel_for_chunks` | 39 files (kernels, families, order families, bindings, `Stored.hpp`, `RangeWriter.cpp`, `BitClosureMatrix.hpp`) |
  | `ParallelForRange(start, end, f, block = 2^14)` (`:253-261`) | `ParallelFor` over blocks | 14 files: `CpuSolverMatvec`, `CpuMatvecPacked`, `PanelProduct`, `LinearAlgebra`, `ViewReadKernels.hpp`, `Elementwise`, `RelationMatrix`, order `Restriction`, `Reduction`, `Sweeps`, `Products`, `Intervals`, `MapFamily.hpp`, `matrix_indexing` |
  | `ParallelForFew(count, f)` (`:177-185`) | on the pool even below 32 items | 7 files: `CpuMatvecHalf`, `CpuMatvecPacked`, `ReduceFamily.hpp`, `MapFamily.hpp`, order `Counts`, `Intervals`, `Products` |
  | `ParallelBlocks(n, work_per_item, f)` (`:276-294`) | inline below 2^17 elementary steps; else `max(32, 4 x threads)` blocks | 12 files: `CpuMatrixFunctions`, `StreamFamily.hpp`, `Kron`, `StructureChecks`, `ViewReadKernels.hpp`, `Gather`, `VectorOps`, order `Sweeps`, `Products`, `Closure`, `Gather.hpp`, `Stored.hpp` |
  | `ParallelBlockMap(rows, cols, block, k)` (`:236-251`) | `ParallelFor` over row blocks | `CpuMatmul.cpp` only |
  | `ParallelCopy(dst, src, bytes)` (`:196-231`) | one memcpy below 4 MiB; one worker per 2 MiB; 64 MiB segments with a Ctrl-C check between | 5 files: `bind_matrix`, `numpy_import.hpp`, `PersistentObject.cpp`, `RangeWriter.cpp/.hpp` |

- **`parallel_for_chunks` is the one scheduler** (`src/core/ParallelUtils.cpp:349-404`): about 16
  chunks per thread (`grain = range / (threads * 16)`, `:371`), claimed from an atomic counter; a
  claimed chunk runs in pieces that double while each takes under 10 ms (`:320-331`), so a worker sees
  a failed loop between pieces. On one thread, for a few items or on a pool worker it runs
  `on_this_thread`: pieces that grow while they are short, with the check for Ctrl-C between them. It is compiled once (the templates keep only `detail::run_chunk<Func>`,
  `ParallelUtils.hpp:132-137`).
- **The pool is coupled to the write-behind**: every chunk claim, and every part on one thread, first
  waits while `write_behind_throttled()` (`src/core/ParallelUtils.cpp:248`, `:290-301`), and
  `LoopProgress::check_interrupt` does the same for loops outside `ParallelFor`.
  `ParallelUtils.hpp:4` includes `WriteBehind.hpp`.
- **What a worker carries from its caller differs by carrier.** `parallel_for_chunks` carries only the
  governing plan (`Shared::plan`, `src/core/ParallelUtils.cpp:278`, `:314`, `:375`;
  `core::Plan::OnWorker`, `include/pycauset/core/MemoryPlan.hpp:168-181`). `run_step_watched` carries
  the plan, the debug-trace state, the thread's placement request and the operation name
  (`src/core/LongRun.cpp:317-326`). So on a pool worker: (a) `debug_trace::set_last` writes the
  worker's own log, which the caller's `start_log` never sees (`src/core/DebugTrace.cpp:61-64`; the
  docstring of `pc.set_order_route` says it: "a build on a worker thread is not listed",
  `python/pycauset/_internal/api/settings.py`); (b) `budget::thread_request()` is -1
  (`src/core/MemoryBudget.cpp:24`), so a storage placed on a worker (`Plan::place`,
  `src/core/MemoryPlan.cpp:263-269`) does not see the caller's `storage="disk"` or `max_in_ram_bytes`;
  (c) `t_op` is null, and `check_interrupt()` reads the loop's own flag instead (`LoopOnWorker`),
  raised when the calling thread was interrupted or any chunk threw; a worker never asks Python.
- **Other threads of the process, outside the pool**: the write-behind's thread
  (`src/core/WriteBehind.cpp:454`, `Plan::serve_only`), the mapper's closer thread
  (`src/core/MemoryMapper.cpp:740`, `serve_only`), the sink's 4 writer threads per `RangeWriter`
  (`kWriters`, `src/core/RangeWriter.cpp:55`, `:189`), the explicit reader's lanes (up to 4,
  `std::async`, `src/core/ReadRoute.cpp:118`, `:133`) and its read-ahead job (`:353`), the slab LU's
  loader copy (`std::async`, `src/compute/ooc/SlabLu.cpp:194`), the save path's copy
  (`std::async`, `src/bindings/bind_persistence.cpp:333`), a blocking step's thread
  (`src/core/LongRun.cpp:321`), and OpenBLAS's own pool.
- **No OpenMP runtime.** `#pragma omp simd` only (10 loops: `CpuMatvecHalf`, `CpuMatvecPacked`,
  `Reductions.cpp:661`, `ReduceAccumulators.hpp:149,846`, `VectorProducts.cpp:52,68`,
  `Spacetime.cpp:132`), compiled with `-fopenmp-simd` (`CMakeLists.txt:321-328`); Eigen's threads off
  (`EIGEN_DONT_PARALLELIZE`, `CMakeLists.txt:314`).
- **Diagnostic counter**: `detail::pool_loops()` counts loops handed to workers
  (`src/core/ParallelUtils.cpp:346-347`), bound as `_pool_loops` (`src/bindings/bind_diagnostics.cpp:34`).

### BLAS and the engine pool

- **Two pools, one budget, a count that never changes.** OpenBLAS's count is
  `blas_threads() = max(1, min(budget, physical_cores()))` (`src/core/ParallelUtils.cpp:114-117`),
  set once at load (`init_thread_budget`, `src/compute/cpu/BlasGuard.cpp:193-201`) and by
  `set_num_threads` (`BlasGuard.cpp:188-191`); nothing else calls `openblas_set_num_threads` (grep).
  The engine's own loops use every logical CPU, OpenBLAS at most the physical cores.
  `physical_cores()` reads sysfs on Linux, `GetLogicalProcessorInformationEx` on Windows,
  `hw.physicalcpu` on macOS (`src/core/ParallelUtils.cpp`). `last_cache_bytes()` beside it reads the
  last-level cache's size the same three ways (0: not reported). A gather of selected rows whose result
  is larger reads them into a buffer and writes each with one copy; a smaller result is written straight
  (`rows_into`, `src/math/Gather.cpp`).
- **Small BLAS calls run inside engine loops**: `blas::dot_double` per 8,192-element block inside a
  `ParallelFor` (`src/compute/cpu/CpuSolver.cpp:46-49`); large calls run on the calling thread, where
  OpenBLAS threads them.
- **`BlasTurn`** (`BlasGuard.cpp:33-65`): held only when `blas_threads() > 1`, the work is at least
  2^24 and the thread holds no turn. It is taken in exactly one place,
  `without_gil` for `kCubic` calls (`src/bindings/bindings_common.hpp`). A kernel reached another way (a lazy product computed on read,
  `MemoryMapper::set_runner`, `src/bindings.cpp:221-232`) takes no turn.
- **Every BLAS wrapper marks its thread busy** (`BlasCall`, `include/pycauset/compute/cpu/Blas.hpp:56-72`),
  from one list of 118 functions (`BlasFunctions.def`, expanded twice). The fork and exit guard
  (`BlasGuard.cpp:92-177`) waits for busy flags and holds new calls; POSIX only.
- **Spin limiting** (`BlasSpin.cpp`): `import pycauset` sets `OPENBLAS_THREAD_TIMEOUT=18`
  (`python/pycauset/__init__.py:24`) and the extension patches the `thread_timeout` symbol of every
  OpenBLAS already loaded (`limit_blas_spin`, `BlasSpin.cpp:315-346`), called first in module init
  (`src/bindings.cpp:273-275`: spin, guard, budget, in that order).
- **A hidden 2^31 dimension cap on an ILP64 library.** `require_blas_dims` throws past `INT_MAX`
  (`src/compute/cpu/CpuKernelsCommon.hpp:92-101`, comment "BLAS is LP64 here (int lengths)"), used by
  10 sites (`CpuLinalg.cpp:786,809`, `CpuMatmul.cpp:690,1048`, `CpuSolverMatvec.cpp:203`,
  `PanelProduct.cpp:172,277,308,360`), while `Blas.hpp:24-25` declares `blas_int = lapack_int = int64_t`
  ("no 2^31 dimension limits"). One of the two is stale; the check refuses work the library can do.

### Long calls

- **`run_watched` runs the work on the calling thread; no thread is started**
  (`include/pycauset/core/LongRun.hpp:6`, `src/core/LongRun.cpp:275-302`). Only a blocking step
  estimated at 0.5 s or more runs on a thread of its own (`cpu::blocking`,
  `include/pycauset/compute/cpu/WorkEstimate.hpp:53-64`, then `run_step_watched`,
  `LongRun.cpp:304-349`).
- **Not every engine call runs watched.** `without_gil` (`src/bindings/bindings_common.hpp`):
  below `watch_from_elements()` (2^18, `LongRun.cpp:34`) the call is not watched; `kEarly`
  calls release the GIL from 2^14 elements (`kGilFreeElements`, `:207`) but are watched only from
  2^18; below both the GIL stays held. Below the threshold a `ParallelFor` polls and reports itself
  (the outside-an-operation path, `LongRun.cpp:174-185`).
- **Bindings that release the GIL without the adapter** (no `run_watched`, no turn; their operand is
  an `order::Relation`, which owns what it reads):
  `_order_line` (`CausalSet.past` / `future`), `_restrict_bits` (restriction), `_order_family`
  (`src/bindings/bind_order.cpp`),
  `_write_behind_flush_now` (`src/bindings/bind_diagnostics.cpp:47`). The GIL audit
  (`tests/engine/test_gil_audit.py`) records only work done while the GIL is held, so it passes these.
  `bind_block.cpp` (4 defs) and `bind_causet.cpp` (12 defs) use no adapter at all.
- **The progress mechanisms, by user** (grep, outside LongRun itself):

  | mechanism | what it does | callers |
  |---|---|---|
  | `ParallelFor` ticks | fraction = items done, Ctrl-C between pieces | every routine on the pool |
  | `LoopProgress` direct | a loop's own fraction | `gemm_watched` (`CpuMatmul.cpp:139`), integer panels (`CpuProductPanels.cpp:134`), tiled GEMM (`TiledGemm.cpp:124`), slab LU / Cholesky (`SlabLu.cpp:316,434,612`), save (`bind_persistence.cpp:96,327`) |
  | `check_interrupt` | Ctrl-C only, on any thread | every path of the pool (`ParallelUtils.cpp`), the stored rows' walks (`StoredRows::together`, `Cursor::get`), inside one long item: order `Closure.cpp`, `Counts.cpp`, `Intervals.cpp`, `Paths.cpp`, `CpuMatvecHalf.cpp`; between steps: `Sprinkler.cpp:44,53`, `CpuBlockKrylov.cpp:559`, `CpuIterative.cpp:79`, `CpuLinalg.cpp` (6), `CpuMatmul.cpp:729`, `CpuMatrixFunctions.cpp` (10), `LuFactor.hpp` (3), `SlabLu.cpp` (8), `WriteBehind.cpp`, `StreamFamily.hpp`, order `Sweeps.cpp` (6), `ParallelCopy` |
  | `cpu::blocking(Work, work, f)` | estimate, own thread from 0.5 s, learns the rate | `CpuLinalg.cpp` (eigh `:291`, eig `:326`, qr `:384,399`, svd `:500`, lstsq `:684`, triangular `:794,817`), `CpuMatrixFunctions.cpp:491,727,779`, `LuFactor.hpp:161`, `SlabLu.cpp:678` (Cholesky) |
  | `begin_blocking_step` alone | an estimate, no thread | `CpuLinalg.cpp` (2: the Bunch-Kaufman inverse, `:834-839` around `?sytrf` / `?sytri`) |
  | `OwnProgress` / `report_progress` | the algorithm's own fraction | `CpuIterative.cpp` / `CpuBlockKrylov.cpp` |
  | none | | `compute_k`'s `LAPACKE_dtrtri` (`CpuSolver.cpp:103`); order `count_product` (`Counts.cpp:177-183`) and intervals (`Intervals.cpp:64-86`): few heavy items with no stop check |

  `Work::Cholesky` is used only by the slab Cholesky (`SlabLu.cpp:678`), which is also the in-RAM
  route (`src/math/Decompositions.cpp:195-199`). `in_watched_operation()` has no caller.
- **The first estimate runs a benchmark**: `rate()` times one 1024^3 `dgemm` on three 8 MiB
  `std::vector`s, the first time a call of 10^9 or more work asks (`src/compute/cpu/WorkEstimate.cpp:111-121`),
  outside the plan and the budget.
- **Operation names**: the Python layer names every public function through two plain C functions,
  `_operation_enter` / `_operation_exit` (`src/bindings.cpp:157-176`, `operation_names.py`); the
  bindings name operators (`OperationName` in `bind_matrix.cpp` 7, `bind_vector.cpp` 5,
  `bind_math.cpp` 5, `numpy_import.hpp`, `bindings_common.hpp`) and the lazy runner
  ("computing a lazy result", `src/bindings.cpp:224-226`). `OperationPhase` is used by the lazy
  runner and save (`bind_persistence.cpp`, 2).
- **One operation-end hook, owned by the order layer**: `set_operation_end_hook(&flush_notices)`
  (`src/bindings/bind_order.cpp:215`) turns the order layer's build notices, raised on any thread, into
  Python warnings when the outermost name ends (`LongRun.cpp:99-103`).
- **The hooks the bindings install** (`src/bindings.cpp:191-196`, `:209`): interrupt poll
  (`PyErr_CheckSignals`, taking the GIL when not held), progress line (bar or a log line a minute,
  `python_progress`), notices, the GIL probe, and the debug event sink. All write through
  `write_stderr`, which re-raises a KeyboardInterrupt lost in `sys.stderr.write` (`src/bindings.cpp:72-102`).

### Traces and counters

- **Three channels in `DebugTrace`**, one per-thread state (`src/core/DebugTrace.cpp:53-64`):
  the last kernel (`set_last`, 27 files, about 160 sites; tag families `cpu.matvec.*`, `cpu.matmul.*`,
  `cpu.dot.*`, `cpu.block.*`, `lazy.*`, `scan.*`, `map.*`, `ooc.*`, `ram.slab_cholesky`, `write_out.*`,
  `gather_rows.*`, `pack_as.*`), the nested kernel log (`start_log` / `stop_log`; `log_only` adds
  facts that are not kernels: `access.bands`, `io.mapped`, `io.write.explicit`, `reduce.columns`,
  `order.route`, `order.plan`, `order.rows`, `order.sweep`, `order.links` from `Access.hpp`,
  `MemoryPlan.cpp`, `RangeWriter.cpp`, `ReadRoute.cpp`, `StoredRows.cpp`, `ReduceFamily.hpp`,
  `RelationMatrix.cpp`, order `Reduction.cpp`, `Sweeps.cpp`), and the last I/O hint (`set_last_io`:
  only `io.prefetch` / `io.discard`, `src/core/IOAccelerator.cpp:76,91`). Events (`debug_mode`):
  kind `kernel` on each `set_last` that differs from the thread's previous one, kind `storage` from
  `PersistentObject.cpp` only.
- **Who reads them**: `pc.last_io_trace` builds its `kernels` list from the kernel log through
  `_trace_open` / `_trace_close` (`src/bindings/bind_diagnostics.cpp:157-183`,
  `python/pycauset/_internal/io_observability.py:106,119`); the atlas classifies a cell's path from the
  kernel log, the access counter and NumPy's export counter (`tests/atlas/atlas.py:1489-1508`,
  `classify` at `:1692-1705`). Operators (`a @ b`), reductions, element-wise functions, `kron`,
  `expm`, `save` and `load` are not traced by `last_io_trace` (its docstring).
- **`AccessCounter`**: its globals live in `src/core/ProcessState.cpp:40-45`; hits come from the
  virtual per-element accessors of `MatrixBase.hpp:91-99` and `VectorBase.hpp:57-61`.
- **`ReadGate` changes the plan**: `Plan::of` answers `Streamed` for storage the gate covers
  (`src/core/MemoryPlan.cpp:289`), and the value reader relies on it (`src/math/Values.hpp:360`). It is
  RAM only (`_debug_read_gate_start` refuses a mapped file, `bind_diagnostics.cpp:207-210`), one gate per
  process, mprotect + SIGSEGV on Linux, VirtualProtect + a vectored handler on Windows.

### Instruction sets

- **Run-time dispatch has three probes**: `cpu_has_avx2`, `cpu_has_avx512_vpopcntdq`, `cpu_has_popcnt`,
  `cpu_has_avx2_f16c` (`src/compute/cpu/CpuKernelsCommon.hpp:103-158`), each a function-local static.
  The dispatched copies (19 `target(...)` functions): `Popcount.cpp` (VPOPCNTDQ, POPCNT; a
  function-pointer table picked once, `:109`), `ZipFamily.hpp` (`span_loop_avx2`: every real
  same-dtype zip functor, not only `+ - * /`), `ReduceAccumulators.hpp:177` (`minmax_span_avx2`),
  `CpuMatvecHalf.cpp` (5, AVX2 + FMA + F16C), `CpuKernelsCommon.hpp` (half conversions, `row_axpy_avx2`),
  `CpuMatvecPacked.cpp:141,147` (`fused4_*_avx2`), `CpuMatmul.cpp:657,915`, order `Products.cpp:70,168`
  (`tile_avx2`), `Spacetime.cpp:93,153` (`minkowski_row_avx2`, `any_avx2`).
- **`tools/check_isa.py` checks 3 of them**: its `REQUIRED` list is `count_vpopcnt<`, `count_popcnt<`,
  `tile_avx2<` (`tools/check_isa.py:36-40`), plus the forbidden `__popcountdi2` call. A `target` that did
  not take in the other 16 copies is not seen. CI runs it on the unstripped Linux build
  (`ci.yml`'s `linux-build` job); `tests/engine/test_popcount.py:24` runs `--calls-only` on the
  installed module.

### Verification

- **The atlas** (`tests/atlas/atlas.py`, 1,788 lines): 14 dtypes, 13 structures (`causal` and
  `c_plus_ct` included), 18 views, N = 16; `OPS` holds about 120 operations plus the generated groups
  (`_astype_ops`, `_pack_ops`, `_shape_ops`, `_math_ops` from `ufuncs.FUNCTIONS`, axis reductions,
  scans). `enumerate_cells` (`:1747-1772`) crosses op x structure x dtype x view x storage under
  `applicable`, then adds every dtype pair (dense, plain) and every structure pair (float64, plain) for
  each two-operand op of `PAIRED_GROUPS`. The oracle compares in PyCauset's result dtype, integer
  wraparound modelled by `_cast` (`:257-275`). The gate test (`tests/atlas/test_atlas.py`) runs storages
  `ram` and `file` and fails on a wrong cell, a harness error, a regression against
  `documentation/dev/atlas/atlas.json.gz`, or a correct cell on the generic or NumPy path; `KNOWN_GAPS`
  and `KNOWN_SLOW` are empty.
- **Not in the atlas**: `cond`, `solve_triangular`, `svd` (full), `lu_factor`, `lu_solve`, `cho_factor`,
  `cho_solve`, `matrix_rank`, `eigvals_arnoldi`, `eigvals_skew`, `eig_skew` (`python/pycauset/_internal/api/linalg.py`,
  `eigen.py`, against `tests/atlas/atlas.py`), every `CausalSet` method (the order families: chain
  ranks, links, intervals, restriction, layers), sprinkling, the constructors and the npy / npz I/O.
- **The past-memory column** (`tests/atlas/past_memory.py`, `test_past_memory.py`): every cell again at
  N = 64 past an 8 MiB limit with the explicit routes forced on (`atlas.past_memory`, `atlas.py:1372-1400`);
  CI runs a subset (42k of 620k cells) inside the atlas step.
- **The read gate** (`tests/atlas/reads.py`) takes every same-dtype, O(n^2), non-linalg RAM cell of the
  atlas except vectors and block grids (`cells`, `:248-262`), views plain / T / scaled_float / conj,
  8 dtypes locally and 3 in CI (`bool,int8,float64`), plus a second pass at sides + 37
  (`ci.yml`'s step "Read gate"), on one thread. So it **does** count `matvec`, `vecmat`, `tensordot_crossed`, casts,
  shapes, gathers, `export`, `getitem`, `save_load` and the causal-matrix structures; it does not count
  `matmul`, `kron`, `inner`, `tensordot_00`, `multi_dot`, `outer` and `dot` (vector operands), the
  `linalg` group, mixed pairs, vectors, block grids, file storage and the order families.
- **`PYCAUSET_LAZY` is a test switch, not an engine setting**: only `tests/conftest.py:22-24` reads it
  (`pc._native._set_lazy`); the package never does.
- **`tests/conftest.py`** also registers the `timed` marker, the `--shard I/N` option, skips `timed`
  under ASan, turns the derived cache off inside `tests/atlas`, and fails a test that leaves a Ctrl-C
  timer running (`:27-91`).
- **Suites that no workflow runs**: `tests/fuzz/test_expr.py` and `tests/fuzz/test_writes.py` (fixed
  programs; `tests/fuzz` is not in `testpaths`, `pyproject.toml:91`, and `fuzz.yml` runs the fuzzers'
  modules, not pytest), `tests/stress/`, `tests/scale/` except `tests/scale/test_no_quadratic_ram.py`
  (`ci.yml`'s `linux` job), `pytest tests/linalg_proof` (CI runs `proof --quick` nightly instead),
  `tests/atlas/large.py`, the full read gate, `tools/check_docs_style.py`, `tools/speed_gate.py` outside
  the batch.
- **C++ tests**: 10 gtest binaries (`CMakeLists.txt:444-504`): memory governor, IO accelerator,
  `io::Stored`, `RangeWriter`, CoW, ParallelUtils, access layout, StoredRows, dtype rules, Int128.
  They link a static archive of the core's objects (`pycauset_core_tests`, `:440-442`).

### Workflows (12)

| workflow | trigger | gates |
|---|---|---|
| `ci.yml` | PR (opened, synchronize, reopened, ready, edited base), push to `main`, `workflow_call` | `scope` picks tiers; lint (ruff 0.16.9, `check_dead_code`, `check_dispatch`, `check_memory`, `check_engine_map`); docs (`mkdocs --strict`); test (Linux + Windows, py3.12: `pytest -m "not timed"` on `testpaths`, `check_isa` and the builder page on Linux, `test_no_quadratic_ram`, the atlas on 4 shards and the I/O column on Linux, whose parts run on machines of their own from one build); doors (Linux: `check_doors`, the compiler's list); full tier only: read gate, `PYCAUSET_LAZY=0` engine suite, `parity.py --no-record`, C++ tests on Linux and Windows |
| `pr-rules.yml` | PR (also labeled / unlabeled, edited) | `check_dispatch`, `check_memory`, `check_layers` (with `check_bypasses`: no new way around a shared layer), `check_pr_rules`, `catalog.py check`; opens a `rule-violation` issue |
| `batch-bench.yml` | push to `r2` (runs when 5 or more commits since the last `ci-batch` run), dispatch | the whole `ci.yml` and `asan.yml`, `speed_gate.py` (instruction counts, limit 1.10), `parity`, `causal`, `bit_products`, `benchmarks/massive.py` in a 1 GB cgroup; commits the runs to `benchmarks/db`; issues `batch-ci-failure`, `benchmark-regression` |
| `asan.yml` | push to `main` (code only), `workflow_call`, PR changing itself | ASan + UBSan build (`-O2 -g1`), `pytest_shards.py 4` with `OPENBLAS_NUM_THREADS=2` |
| `fuzz.yml` | nightly 02:17, dispatch, PR changing the harness | `tests.fuzz.fuzz` (60 min), `tests.fuzz.expr` (20 min), `linalg_proof --quick`, the `timed` tests (retried once); files `fuzz` issues |
| `wheels.yml` | push to `main` changing the build, dispatch, `workflow_call` | cibuildwheel, `test_wheel.py` (smoke + suites) |
| `publish.yml` | release published, dispatch | `check_pypi_release.py`, wheels, sdist, PyPI upload |
| `docs.yml` | release published, dispatch | deploys the site |
| `catalog.yml` | push to `r2` changing the catalog | renders `BUG_CATALOG.md` |
| `board-status.yml` | PR | `tools/board_status.py` moves board cards |
| `full-ci-once.yml` | PR | removes the `full-ci` label once the push's run starts |
| `windows-checks.yml` | push of `tools/wincheck/jobs.json` on listed branches, dispatch | owed Windows runs (`tools/wincheck/`) |

`ci.yml` has no `push: r2` trigger: r2 runs CI only through the batch, every 5 merged PRs
(`batch-bench.yml:56-59`).

### Tools

Beside the gates of the next section: `board_status.py` (moves the board's cards),
`check_builder.js` (the builder page in a headless browser; run by `tests/engine/test_build.py`),
`check_math_rendering.js` (by hand, in a browser console), `dispatch_ratchet.json`, `figures/`
(12 figure scripts), `mkdocs/` (site hooks), `wincheck/` (the Windows job scripts).
`pytest_shards.py` is run by `ci.yml` (the atlas) and by `asan.yml`. The engine-map check
(`tools/check_engine_map.py`) wires the thread pool (`run.threads`), the BLAS turn
(`run.blas_turn`) and the kernel traces (`run.trace`) as layers, and its `run.long` pattern covers
`LoopOnWorker`, `OwnProgress` and `begin_blocking_step`.

### Build

- One object library `pycauset_core` (101 sources, `CMakeLists.txt:198-300`, `:309`) linked into one
  module `_pycauset` (11 binding units, `:340-352`); hidden visibility and a version script leave
  `PyInit__pycauset` the one export on Linux (`:330-331`, `:364-368`, `cmake/module_exports.map`).
- Flags that decide values or ISA: `-ffp-contract=off` (`:60-62`), no global `-march` (`:64-68`),
  `-fopenmp-simd` (`:321-328`), `EIGEN_DONT_PARALLELIZE` (`:314`), `PYCAUSET_WERROR` (`:317-320`, on in
  CI's `linux-build` job).
- Dependencies: Python 3.10+, pybind11 2.x (2.12.0 fetched otherwise), Eigen 3.4 (installed or 3.4.0
  fetched, a hand-made target), Spectra 1.0.1 headers, scipy-openblas64 found through Python
  (`:101-171`).
- Split units for compile memory (each one template header compiled by several small units):
  `ValuesInt.cpp` / `ValuesUInt.cpp` / `ValuesReal.cpp` / `ValuesComplex.cpp` (the value reader and
  `PYCAUSET_VIEW_READ` per compute type, with `extern template` in `Values.hpp`, 12 lines);
  `ZipArithmetic`, `ZipCompare`, `ZipBitwise`, `ZipDivision`, `ZipShiftPower`, `ZipExtremum`,
  `ZipFloatFunctions` (one operator group each over `ZipFamily.hpp`); `ElementwiseMath`,
  `ElementwisePredicates`, `ElementwiseTranscendental`, `ElementwiseParams` (over `MapFamily.hpp`);
  `ReduceInt8` ... `ReduceComplex128` (the reductions' kernels, one compute type each,
  over `ReduceWhole.hpp` and `ReduceLines.hpp`); `CpuSolverMatvec` / `CpuMatvecPacked` / `CpuMatvecHalf`.

## Adoption

Columns dtype, class, family, reads and writes belong to the routines' own areas (products, solvers,
order layer); here they are `n/a` unless read here. The cells this chapter owns are plan
carried, sizes, scratch and progress.

| routine | entry | dtype | class | reads | plan | sizes | writes | scratch | progress | lazy |
|---|---|---|---|---|---|---|---|---|---|---|
| any pooled loop | `ParallelFor` (`ParallelUtils.hpp:149`) | n/a | n/a | n/a | part: carried to workers, placement request and trace not (`ParallelUtils.cpp:314`) | own constants (32 items, 16 chunks a thread) | n/a | n/a | yes: ticks, inline loops below 32 items have none (`ParallelUtils.hpp:163-167`) | n/a |
| copy kernels | `ParallelBlocks` (`:276`) | n/a | n/a | n/a | part (as above) | own constant 2^17 steps | n/a | n/a | yes | n/a |
| `A.copy()`, imports | `ParallelCopy` (`:196`) | n/a | n/a | n/a | n/a | own constants (4 MiB, 2 MiB a worker, 64 MiB segments) | raw memcpy | n/a | part: Ctrl-C between 64 MiB segments, no fraction | n/a |
| `pc.set_num_threads` | `set_num_threads` (`BlasGuard.cpp:188`) | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `A @ B` dense, large | `gemm_watched` (`CpuMatmul.cpp:67`) | n/a | n/a | n/a | n/a | own panel rule (more than 2 x 10^10 flops and 512 rows) | n/a | n/a | yes: tick per panel (`:139`) | n/a |
| integer and thin products | `CpuProductPanels.cpp` | n/a | n/a | n/a | yes: band from the claim (`:105`) | plan claim | sink (`res.rows`) | PoolScratch (`:107`) | yes: tick (`:134`) | n/a |
| tiled GEMM past RAM | `TiledGemm.cpp` | n/a | n/a | n/a | n/a | n/a | n/a | n/a | yes: tick (`:124`) | n/a |
| eigh, eig, qr, svd, lstsq | `CpuLinalg.cpp:291,326,384,500,684` | n/a | n/a | n/a | n/a | n/a | n/a | n/a | yes: `cpu::blocking` | n/a |
| symmetric / Hermitian `inv` | `CpuLinalg.cpp:834-839` | n/a | n/a | n/a | n/a | n/a | n/a | vector (`ipiv`) | part: `begin_blocking_step` only, the calls on the calling thread: no live line, no notice | n/a |
| `compute_k` | `CpuSolver.cpp:103` | n/a | n/a | n/a | n/a | n/a | raw `writable_row` | vector per column | no: raw `LAPACKE_dtrtri`, no estimate | n/a |
| LU (solve, det, inv, lu) | `LuFactor.hpp:161` | n/a | n/a | n/a | n/a | n/a | n/a | n/a | yes: blocking + checks between panels | n/a |
| slab LU, Cholesky | `SlabLu.cpp:316,434,612,678` | n/a | n/a | n/a | yes | part: slab group from `claimed()` | n/a | n/a | yes: ticks, checks, blocking `?potrf` | n/a |
| expm, sqrtm, logm | `CpuMatrixFunctions.cpp:491,727,779` | n/a | n/a | n/a | n/a | n/a | n/a | n/a | yes: blocking + 10 checks | n/a |
| top-k eigen (Krylov, Arnoldi) | `CpuIterative.cpp:79`, `CpuBlockKrylov.cpp:559` | n/a | n/a | n/a | n/a | n/a | n/a | vector per pass | yes: `OwnProgress`, `report_progress`, checks | n/a |
| save | `bind_persistence.cpp:96,327` | n/a | n/a | n/a | yes (`entry_plan`) | n/a | n/a | n/a | yes: tick per piece, phases | n/a |
| `save_npy` write | `bind_persistence.cpp:470-480` | n/a | n/a | n/a | yes (`entry_plan("save_npy")`) | n/a | Destination | n/a | yes: `without_gil` | n/a |
| `CausalSet.past`, `future` | `_order_line` (`bind_order.cpp:249`) | n/a | n/a | relation cursor | no | n/a | n/a | n/a | no: raw GIL release, serial loop, no check | n/a |
| restriction | `_restrict_bits` (`bind_order.cpp:170`) | n/a | n/a | n/a | n/a | n/a | n/a | n/a | part: pooled loops poll by the outside path; no name, no pins | n/a |
| coordinate edits | `_moved_matrix` (`bind_order.cpp:269`) | n/a | n/a | n/a | n/a | n/a | n/a | n/a | part: as above | n/a |
| relation counts, count products | order `Counts.cpp:177-183` | n/a | n/a | n/a | n/a | n/a | n/a | n/a | no: one item per worker, no stop check | n/a |
| intervals | order `Intervals.cpp:64-86` | n/a | n/a | n/a | n/a | n/a | n/a | n/a | no: 16 heavy items, no stop check | n/a |
| half-precision matvec | `CpuMatvecHalf.cpp:219-224` | n/a | n/a | n/a | n/a | n/a | n/a | part: `new float16_t[]` per tile (`:272`) | part: one item per worker, no stop check | n/a |
| transitive closure | order `Closure.cpp:53` | n/a | n/a | n/a | n/a | n/a | n/a | n/a | yes: `check_interrupt` | n/a |
| sprinkling | `Sprinkler.cpp:44,53` | n/a | n/a | n/a | n/a | n/a | n/a | n/a | part: checks, no fraction | n/a |
| lazy result on first read | `MemoryMapper::set_runner` (`bindings.cpp:221`) | n/a | n/a | n/a | n/a | n/a | n/a | n/a | yes: watched as "computing a lazy result" | yes (recipes) |
| work estimate probe | `rate()` (`WorkEstimate.cpp:111`) | n/a | n/a | n/a | no | own constant n = 1024 | n/a | vector (3 x 8 MiB) | n/a | n/a |
| `pc.last_io_trace` | `io_observability.py:106,119` | n/a | n/a | n/a | yes: reports the plan | n/a | n/a | n/a | n/a | n/a |

## Key call paths

- **A pooled loop**: `ParallelFor` (inline below `max(threads, 32)` items) ->
  `parallel_for_chunks` (about 16 chunks a thread, pieces that double under 10 ms) -> each claim
  waits on `write_behind_throttled()` -> workers carry the governing plan (`Plan::OnWorker`) ->
  `LoopProgress` from the calling thread.
- **A long binding call**: `without_gil` -> from 2^18 elements `run_watched` (the work on the
  calling thread; Ctrl-C poll, progress after 5 s) -> a blocking LAPACK step estimated at 0.5 s or
  more -> `cpu::blocking` -> `run_step_watched` (its own thread, carrying plan, trace state,
  placement request and operation name).
- **Ctrl-C**: the interrupt poll installed by `bindings.cpp` -> `check_interrupt()` between the
  pieces of every loop and walk and inside long items, `ParallelCopy` between 64 MiB segments -> `interrupted`
  -> KeyboardInterrupt.
- **`pc.last_io_trace()`**: `ops._traced` -> `_trace_open` (`debug_trace::start_log`) -> kernels'
  `set_last` and `log_only` lines on the calling thread -> `_trace_close` -> `io_observability`.
- **An atlas cell**: `enumerate_cells` -> the op on PyCauset and on NumPy -> compare in PyCauset's
  dtype -> classify the path from the kernel log, the access counter and NumPy's export counter.
- **A PR**: `ci.yml` (lint: `check_dead_code`, `check_dispatch`, `check_memory`,
  `check_engine_map`; docs; tests on Linux and Windows; the atlas on 4 shards) and `pr-rules.yml`
  (`check_pr_rules`).

## Where to read more

- Threads: `include/pycauset/core/ParallelUtils.hpp` (each helper's rule in its comment);
  `documentation/internals/Build System.md` ("A parallel loop compiled once").
- Long calls: `include/pycauset/core/LongRun.hpp` (the header is the spec); `documentation/internals/Out of Core.md`
  ("Ctrl-C and progress"); `documentation/internals/Bindings & Dispatch.md` (the GIL thresholds);
  `documentation/dev/design/INTERRUPT_RESUME.md` (shelved design; its section 1 describes what exists).
- BLAS: `include/pycauset/compute/cpu/Blas.hpp`, `documentation/dev/design/ONE_OPENBLAS.md`,
  `documentation/internals/Compute Architecture.md` (LAPACK, Parallelism and SIMD).
- Traces: `include/pycauset/core/DebugTrace.hpp`; `pc.last_io_trace` and `pc.set_io_trace` docstrings
  (`python/pycauset/_internal/api/settings.py`); `documentation/dev/design/ATLAS.md`.
- Gates and harness: `documentation/project/protocols/Adding Operations.md` §6 (the list of gates and
  their CI column), `documentation/internals/Testing & Benchmarks.md`, `tests/README.md`,
  `tools/README.md`, `documentation/dev/design/ACCESS_PLANNER.md` §2, `documentation/dev/atlas/READS.md`,
  `BENCHMARKS.md` ("The database"), `tools/wincheck/README.md`.
- Build: `CMakeLists.txt` (each block commented), `documentation/internals/Build System.md`.
