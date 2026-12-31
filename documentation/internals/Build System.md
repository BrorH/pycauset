# Build System (Canonical Workflow)

Box in the engine map: [[internals/engine-map/Runtime and verification|Runtime and verification]] ("Build").

This page documents **how PyCauset is built** and where build configuration lives.

## Canonical build: pip + scikit-build-core

PyCauset’s canonical build path is Python packaging via `pyproject.toml` using **scikit-build-core**, which drives **CMake**.

That means:
- The “real” build configuration lives in `CMakeLists.txt`.
- Running `pip install .` or `pip install -e .` will configure and build the C++ extension.

## Why this matters

- It prevents having multiple divergent build systems.
- It matches how users install from PyPI (prebuilt wheels or source builds).
- It reduces version/installation confusion by making “pip build” the source of truth.

## Where compiler flags and warnings live

- **Compiler flags / warning suppressions / link settings** live in `CMakeLists.txt`.
- The scripts add none of their own: `tools/build.ps1` calls pip (pip → scikit-build-core → CMake uses the flags of `CMakeLists.txt`), `tools/build.sh` runs `cmake --build` on the configured tree.

## Developer workflows

### Editable install (recommended for development)

- `pip install -e .`

This builds the native extension and installs the Python package in editable mode.

### Non-editable build (local install)

- `pip install .`

### Passing CMake options

scikit-build-core supports passing CMake configuration through environment variables.

Common patterns:

- Set CMake arguments:
  - `CMAKE_ARGS="-DBUILD_TESTS=ON" pip install -e .` (also builds the C++ gtest suite)

- Build type: `-DCMAKE_BUILD_TYPE=Release` (Ninja and Makefiles are single-config; wheels are
  Release, -O3 / /O2).

### Windows in-tree build (MSVC)

From an "x64 Native Tools" prompt (or after `vcvars64.bat`), as CLAUDE.md gives it:

```
cmake -S . -B build/win_msvc -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/win_msvc
copy build\win_msvc\_pycauset.pyd python\pycauset\
```

One module (the core is linked into it). CI's Windows runner compiles with VS 18 (MSVC
14.5x): after a change to a kernel header, compile with it too where it is installed (its
`vcvars64.bat`, the same two cmake commands into `build/win_msvc18`, nothing copied).

### In-tree development build

Rebuilding only the extension, without reinstalling:

```
tools/build.sh                     # the extension, all cores, then strips and copies it
tools/build.sh all                 # every target (the C++ unit tests too)
JOBS=2 tools/build.sh              # fewer parallel compiles (less memory)
PYTHONPATH=python python -m pytest -q -p no:cacheprovider
```

Sources may be edited while it runs: make rebuilds an object only when its source is newer, so
a file edited while it was compiling would keep the old object; `build.sh` touches every source
and header changed after the build started and builds again before copying (a failed build
touches them too, so the next one does not keep an object compiled from the old text). Run one
build at a time: two `make`s in one build directory race on the same objects.

CMake fetches Eigen's and Spectra's headers as GitLab and GitHub release archives when no installed
copy is found, under pip too, and pybind11 2.12 as well without pip's build environment
(CMakeLists.txt, `FetchContent`). On Debian and Ubuntu, `apt install libeigen3-dev libspectra-dev`
provides both headers. Where those downloads are refused (a sandbox or
proxy that allows `git clone` but not archive URLs), point CMake at local copies instead:

```
pip install "pybind11<3"
git clone --depth 1 -b v1.0.1 https://github.com/yixuan/spectra.git /tmp/spectra
cmake -S . -B build/cpp -DCMAKE_BUILD_TYPE=Release \
      -Dpybind11_DIR=$(python -m pybind11 --cmakedir) -DSPECTRA_INCLUDE_DIR=/tmp/spectra/include
```

### Compile time and memory

The engine is template-heavy: a kernel is one template instantiated per element type, view and
class (Adding Operations). The cost lands on few translation units, and a unit that instantiates
everything needs both time and memory. Every unit measured alone before the split (GCC 13, -O3):

| unit (before) | time | peak memory |
|---|---|---|
| `math/ScalarOps.cpp` (12 result dtypes) | 1,102 s | 8.7 GB (with GCC's collection tuned; 13.6+ GB without) |
| `math/Compare.cpp` (6 operators) | 381 s | 6.8 GB |
| `compute/cpu/CpuElementwise.cpp` (4 operators x 12 dtypes) | 365 s | 7.1 GB |
| `math/ViewRead.cpp` (3 wide types) | 225 s | 5.0 GB |
| everything else | < 80 s each | < 2 GB |

45 minutes of compiling, one unit at a time (two of these at once ran out of 15 GB). Each is now
a header of templates compiled by small units, split along the dimension that multiplies the
work: `ScalarKernels.hpp` (since replaced by the map family, `MapFamily.hpp`, in
`ScalarOps.cpp`: 1.45 GB), `CompareKernels.hpp` (one kind of right-hand side per unit; since
replaced by the zip family's comparisons, `ZipCompare.cpp`; "An operator in the row function" below),
`CpuElementwiseKernels.hpp` (since replaced by the zip family, `ZipFamily.hpp`, in
`ZipArithmetic.cpp`), `ViewReadKernels.hpp` (one wide type per unit; since
compiled for every compute type with the value reader, `Values*.cpp`: 1.35 GB). At that step every unit needed at most 2.35 GB. Measured after the split (4 jobs):

| change | rebuild before | after |
|---|---|---|
| clean build | ~45 min | 10.8 min (peak 9.4 GB for the machine) |
| `math/ScalarOps.cpp` (the scalar-op rules) | ~18 min | 9 s |
| the comparisons' kernel header (now `ZipCompare.cpp`) | ~6.5 min | 2.6 min |

A clean build is CPU-bound now (about 2,400 s of compiling on 4 cores). Rule: keep every unit
under ~2.5 GB; when one grows past it, split it the same way (or cut instantiations: an operator
known at compile time instantiates only its kernels).

New kernels later grew two of them past the rule (the integer element-wise units to
3.6 GB, the compare units to 3.7 GB; four at once lost a 16 GB CI runner). Split again:
the integer element-wise units by result width and the comparisons by kind of right-hand side
(both since replaced by the zip family). (The sixteen scalar-op kernel units of that time are gone:
the scalar ops are one functor per operator on the map family.) `CpuSolver.cpp` (3.3 GB) gave its matrix-vector
products and their kernels to `CpuSolverMatvec.cpp`: 2.4 / 0.9 GB (since split by family: the packed and half-precision kernels in units of their own, the dense LAPACK solvers all in `CpuLinalg.cpp`). That step left one unit at
2.64 GB, above the rule. Measured since on Linux (GCC 13, Release, each unit compiled alone,
2026-12-07): 84 units, 987 CPU-seconds, every unit under the rule; the largest are
`CpuIterative.cpp` (Eigen and Spectra) at 1.75 GB and `bind_matrix.cpp` at 1.30 GB.

**An operator in the row function.** The comparisons were once three kinds of unit per
operator (18 units, each compiling every reader, tile loop and structure rule for its own
operator: about 1,160 CPU-seconds and 160 MB of object files for the six). Moving the operator
into the row functions alone cut that to three units, 16.5 MB of object files. The zip family
(`ZipFamily.hpp`) keeps the rule: an operator is a small functor, the readers and tile loop are
compiled once per compute dtype around it, and a bool result's bits are written a word at a
time from 64 results (`zip_bits`) or from the operands' words (`whole_words`). Do the same where
an operator or mode multiplies a whole kernel: keep it out of everything but the innermost
loop's function.

**A parallel loop compiled once.** `ParallelFor` (core/ParallelUtils.hpp) is called from some
4,600 template instantiations of the kernels. It was a template in whole: every call site
compiled its own chunk scheduler, and with it its own task (`std::packaged_task`, `std::bind`,
a `std::future`, a `std::shared_ptr` control block, two `std::function` wrappers), each a class
with a vtable and a type name of about a kilobyte. Measured with VS 2022 on the 10-core
Windows machine: 24 MB of the 65 MB core library were those type names (its `.data`
section), and most of its code was the schedulers. Now the template keeps only the inline
loop for short ranges and one function per call site, `detail::run_chunk<Func>` (the loop
over one chunk, so `func` is still inlined into it); the scheduler
(`detail::parallel_for_chunks`, ParallelUtils.cpp) takes that function as a pointer and
queues one small task type through `ThreadPool::post`. One indirect call per chunk (about 16
chunks a thread). Clean build 2,909 -> 1,351 CPU-seconds (174 -> 81 s wall), the core
library 65.1 -> 19.0 MB, the extension 11.9 -> 5.3 MB. The rule: a template that every kernel
instantiates holds only what depends on its argument; a type-erased wrapper
(`std::function`, `std::packaged_task`) built from a template argument is one class per
instantiation. To look for the next one: the sizes of the library's sections
(`dumpbin /headers`) and the strings in `.data` (type names start with `.?AV`).

**A stored type for each compute type, not every one.** The map family (`MapFamily.hpp`) once
compiled each integer operation's whole kernel for every stored integer dtype under every
integer compute type: 8 x 8 kernels for abs, sign, the integer powers, the scalar ops, clip,
round and the rest, of which promotion::compute_dtype_for gives 12 (each type into itself, and
uint8 in int16 / int32, uint16 in int32, uint32 in int64). That grew with uint8/16/32 becoming
compute types (R2), and it was 37-53% of the three heaviest units (clang `-ftime-trace`: 93% of
their time was optimizing and emitting code, the parsing a few seconds). `stored_as` (DTypeDispatch.hpp, one for
the map, zip and scan families) is `compute_dtype_for` read backwards, those pairs only; any other pair is a logic_error, never a silent
path. Measured on Linux (GCC 13, Release, 4 jobs, 2026-12-21): `ElementwiseMath.cpp` 557 ->
298 CPU-s and 4.0 -> 2.8 GB, `ScalarOps.cpp` 339 -> 140 s, `ElementwiseParams.cpp` 212 -> 101 s;
the clean build 3,478 -> 2,812 CPU-s, 890 -> 723 s wall, its longest unit 514 -> 299 s.
That left `ElementwiseMath.cpp` the longest unit and over the 2.5 GB rule (about 40 functors over
every compute type): its nineteen transcendental functions (exp ... arctanh, no integer loops and
nothing shared with the rest) are a unit of their own, `ElementwiseTranscendental.cpp`, as the
predicates are. `ElementwiseMath.cpp` 296 -> 143 CPU-s and 2.76 -> 2.42 GB, the new unit 94 s and
1.6 GB; the clean build 2,812 -> 2,495 CPU-s, 723 -> 643 s wall, its longest unit 299 -> 144 s
(`ElementwiseMath.cpp`, then `ValuesInt.cpp` at 136 s). To profile a build: `tools/build_profile.py` (a compiler launcher that
records every unit's time and peak memory, and their ranking); for the templates inside a unit,
compile it with clang's `-ftime-trace`.

**A unit a compute type for the reductions.** Some thirty reductions (an accumulator each, whole and
along an axis) times twelve compute types were compiled in three units, two of them the longest of
the build. The entries (`Reductions.cpp`, `ReductionsAxis.cpp`) now only pick the compute type and
call its kernels, declared in `ReduceKernels.hpp`, defined in `ReduceWhole.hpp` and
`ReduceLines.hpp`, and compiled one compute type a unit (`ReduceInt8.cpp` ... `ReduceComplex128.cpp`).
The kernels' types are in anonymous namespaces, so a unit's instantiations are its own; only the
kernels of its type (`WholeReductions<C>`, `LineReductions<C>`) are visible outside. A new reduction
adds a kernel to one of the two headers, never a unit. Measured on Linux (GCC 13, Release, 4 cores,
31 December 2026):

| unit | before | after |
|---|---|---|
| `ReductionsAxis.cpp` | 482 s, 4.3 GB | 8 s, 0.6 GB |
| `Reductions.cpp` | 340 s, 4.0 GB | 79 s, 1.9 GB |
| `ReductionsAxisOrder.cpp` | 172 s, 2.9 GB | gone |
| the twelve units of a compute type | | 67-79 s, 1.3 GB each |
| together | 993 CPU-s | 954 CPU-s |

Compiled apart, GCC inlines and spills differently: a kernel's row function is `PYCAUSET_NOINLINE` and
its per-element step `PYCAUSET_SCALAR_INLINE` where that was measured (`ReduceAccumulators.hpp`), and
such a split is counted old against new.

**The value reader's constructor, once.** `values::Reader<C>` (Values.hpp) is instantiated in
`Values*.cpp` and declared `extern template` everywhere else, but that does not cover a member
defined in the class (it is inline): each unit that makes a reader compiled the constructor again,
with its binding of every class and stored dtype, about 2 to 3 s for each compute type, though the
units called the one in `Values*.cpp` (two calls in `Reductions.cpp` aside). It is defined after the
class now. Keep it, and anything else heavy in an `extern template` class, out of the class body.
The smaller units then lost inlined row helpers: GCC lets inlining grow a unit by 40% of its size,
and about 20 of 227 calls at 32 x 32 took 300 to 1,600 instructions more. The engine is compiled with
60% (`--param=inline-unit-growth=60`, CMakeLists.txt), which gives them back; 80% and more took
longer to compile. The number is tuned to GCC 13,
the release wheels' compiler: measure it again when that changes. Measured on Linux
(GCC 13, Release, 4 jobs, 31 December 2026): the build 4,626 -> 4,151 CPU-s; units over 2.5 GB 9 -> 0;
the longest, `ElementwiseMath.cpp`, 308 -> 287 s and 3.7 -> 2.4 GB.

**The element-wise walk compiled once.** Every functor of the map and zip families once compiled the whole
once-through walk (reading, tiles, mirrored halves, the sink) for each of its types: nine tenths of a zip unit's code. The walk
now takes the functor's span loops as pointers (`AnyStep`, StreamFamily.hpp) and is compiled in four units of its own
(`StreamWalks*.cpp`, the only ones that include `StreamWalks.hpp`): no other unit has its definition, so a new functor cannot
compile it again. Measured on Linux (GCC 13, Release, 4 jobs, 31 December 2026), CPU-seconds:

| unit | before | after |
|---|---|---|
| `ElementwiseMath.cpp` | 288 | 30 |
| `ScalarOps.cpp` | 202 | 32 |
| `ElementwisePredicates.cpp` | 189 | 14 |
| `ZipCompare.cpp` | 171 | 24 |
| `ElementwiseTranscendental.cpp` | 166 | 17 |
| `ZipArithmetic.cpp` | 133 | 8 |
| `Select.cpp` | 120 | 19 |
| `StreamWalksInt.cpp`, `...UInt`, `...Real`, `...Complex` | | 84, 59, 40, 35 |
| the clean build | 4,176 | 2,680 |

The module went from 123 to 80 MB (not stripped).

**One module, no export tables.** The core was a shared library of its own, and on Windows
both it and the extension exported every symbol (`WINDOWS_EXPORT_ALL_SYMBOLS`): 28,521 names in
the core's export table, ~210 characters each (5.7 MB of names), for the 178 the extension
imported, and 15,794 in the extension, which needs one (`PyInit__pycauset`). An exported function
is also never dropped by the linker. The core is now an object library (`pycauset_core`, compiled
once) linked into the extension (the C++ tests take its objects from a static archive of them, so
each links only what it uses). On Linux the engine and the bindings are compiled with hidden
visibility and a version script (`cmake/module_exports.map`) leaves `PyInit__pycauset` the one
exported symbol. VS 2022 Release: extension and core 5.2 + 19.5 MB -> one module of 13.8 MB (the
extension alone without its exports: 1.7 MB); the links take 1-3 s either way, so build time does
not move. Linux wheel (GCC 13, stripped): 2.7 + 20.4 MB -> 21.9 MB, `nm -D --defined-only` lists
`PyInit__pycauset` alone (it had no export table to lose, only the second file). An object library and not a static one: a static library's objects are linked only when
referenced, and every object is wanted (as with the shared library).

Configure the in-tree build as **Release** (`cmake -S . -B build/cpp -DCMAKE_BUILD_TYPE=Release`)
before timing anything: wheels are built Release (`-O3`, scikit-build-core's default), and
at RelWithDebInfo (`-O2`) GCC leaves loops that need a runtime alias check scalar, so
element-wise kernels measure several times slower than what users get.

## Wrapper scripts policy

Convenience scripts **remain wrappers**: `tools/build.ps1` around the pip commands, `tools/build.sh` around the in-tree CMake build that CLAUDE.md gives.

- Allowed: wrappers calling pip or `cmake --build` with standard arguments.
- Not allowed: scripts that introduce their own compiler flags or dependency logic.
- `tools/win_sampler.py` is a sampling profiler for the Windows build (a second process that
  suspends one thread of a Python process and walks its stack with dbghelp; its docstring has
  the build flags that give the engine PDBs at Release optimization).
- `tools/build.sh` wraps the in-tree development build above (`cmake --build`, the configured
  flags, no compiler flags of its own): it removes a stale `libpycauset_core.so` of the old
  two-library layout, strips the module (`strip --strip-unneeded`, or `strip -x`) and copies it
  into `python/pycauset/` (the unstripped one stays in `build/cpp`).

## tools/build.ps1

`tools/build.ps1` is intentionally small and only wraps `pip`.

- Editable install (default): `./tools/build.ps1`
- Non-editable install: `./tools/build.ps1 -Action install`
- Build a wheel into `dist/`: `./tools/build.ps1 -Action wheel`
- Remove what pip / scikit-build left first: `./tools/build.ps1 -Clean` (`dist/`, `_skbuild/`,
  `build/cp*`; never `build/cpp` or `.pycauset/`).

The script runs in the repository root, wherever it is started from.

### Choosing a Python

- Resolve via Windows py launcher: `./tools/build.ps1 -PythonVersion 3.12`
- Use an explicit interpreter: `./tools/build.ps1 -PythonExe C:\\Path\\To\\python.exe`

### Passing CMake arguments

Use `-CMakeArg` to add flags for this run (it appends to `CMAKE_ARGS` for the pip build):

- `./tools/build.ps1 -CMakeArg "-DCMAKE_BUILD_TYPE=Release"`
