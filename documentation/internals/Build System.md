# Build System (Canonical Workflow)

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
  - `-DENABLE_CUDA=ON` stops CMake with a fatal error: the CUDA code is parked in
    `experimental/cuda` and does not build against the engine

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
work: `ScalarKernels.hpp` (`ScalarKernels*.cpp`: one integer result dtype per unit, a float or
complex one in two; below), `CompareKernels.hpp` (one kind of right-hand side per unit: `ComparePair.cpp`,
`CompareScalar.cpp`, `CompareScalarInt.cpp`; "An operator in the row function" below),
`CpuElementwiseKernels.hpp` (one operator and kind of result dtype per `CpuElementwise*.cpp`;
integer division has no kernel at all), `ViewReadKernels.hpp` (one wide type per
`ViewRead*.cpp`). At that step every unit needed at most 2.35 GB. Measured after the split (4 jobs):

| change | rebuild before | after |
|---|---|---|
| clean build | ~45 min | 10.8 min (peak 9.4 GB for the machine) |
| `math/ScalarOps.cpp` (the scalar-op rules) | ~18 min | 9 s |
| `math/ScalarKernels.hpp` | ~18 min | 3.4 min |
| `compute/cpu/CpuElementwiseKernels.hpp` | ~6 min | 2.0 min |
| `math/CompareKernels.hpp` | ~6.5 min | 2.6 min |

A clean build is CPU-bound now (about 2,400 s of compiling on 4 cores). Rule: keep every unit
under ~2.5 GB; when one grows past it, split it the same way (or cut instantiations: an operator
known at compile time instantiates only its kernels).

New kernels later grew two of them past the rule (the integer element-wise units to
3.6 GB, the compare units to 3.7 GB; four at once lost a 16 GB CI runner). Split again:
`CpuElementwise{Add,Subtract,Multiply}IntWide.cpp` take the 32 / 64-bit integer results
(`kIntegerWidth`; the `*Int.cpp` units keep 8 / 16-bit), and the comparisons are three kinds of
unit, for two matrices, for a matrix against a float or complex 1 x 1 operand and against an
integer or bool one (`kCompareUnit`; the matrix-pair unit forwards the scalar cases, and the
kernels of the other kinds are templates on the unit compiled out by `if constexpr`). Measured:
integer element-wise 1.9 / 2.1 GB. The scalar-op kernels likewise (3.4-3.7 GB per unit): one integer
result type per `ScalarKernels{Int,Uint}{8,16,32,64}.cpp`, and the float / complex result types in
two units each, dense sources (`ScalarKernels{Float32,Float64,Complex64,Complex128}.cpp`) and
structured ones (`*Structured.cpp`; `run_for_result<R, Part>`, `run_exact` routes by the
source's structure): 2.1 GB, 1.2 / 2.6 GB. `CpuSolver.cpp` (3.3 GB) gave its matrix-vector
products and their kernels to `CpuSolverMatvec.cpp`: 2.4 / 0.9 GB. That step left one unit at
2.64 GB, above the rule. Measured since on Linux (GCC 13, Release, each unit compiled alone,
2026-12-07): 84 units, 987 CPU-seconds, every unit under the rule; the largest are
`CpuIterative.cpp` (Eigen and Spectra) at 1.75 GB and `bind_matrix.cpp` at 1.30 GB; the scalar
kernel units take 0.42-0.64 GB.

**An operator in the row function.** The comparisons were those three kinds of unit once per
operator (18 units, each compiling every reader, tile loop and structure rule for its own
operator: 33 / 71 / 90 CPU-seconds and 1.2 / 2.2 / 3.3 GB with GCC 13, about 1,160 CPU-seconds
and 160 MB of object files for the six). Now the operator is a template argument only of the row
functions (`scalar_row`, `pair_row`, `view_pair_row`, `bits_row`, `sym_pair_upper_row` in
`CompareKernels.hpp`: a few lines around one loop), a kernel picks its row function once per
call by the runtime operator and calls it per row or tile through the pointer, and everything
around it is compiled once per dtype: `ComparePair.cpp`, `CompareScalar.cpp`,
`CompareScalarInt.cpp`, 38 / 55 / 60 CPU-seconds, 1.3 / 1.9 / 2.0 GB, 16.5 MB of object files;
a change to `CompareKernels.hpp` rebuilds in 1.1 minutes on 4 cores, and the stripped core
library (then a file of its own; see "One module" below) went from 113 to 69 MB. The atlas timing of `eq`, `lt` and `ge_scalar` did not move.
Do the same where an operator or mode multiplies a whole kernel: keep it out of everything but
the innermost loop's function.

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
