cmake_minimum_required(VERSION 3.24)

# Policy settings: CMP0135 (timestamps of downloaded archives) and CMP0169 (the
# FetchContent_Populate calls below stay allowed).
if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()
if(POLICY CMP0169)
  cmake_policy(SET CMP0169 OLD) # Allow FetchContent_Populate
endif()

project(pycauset LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Layer enforcement (documentation/dev/design/LAYER_ENFORCEMENT.md): the keys' file grants and the
# planted violations that must not compile. tools/check_layers.py fails if this line goes.
include(cmake/enforcement/Enforcement.cmake)

# Unity (jumbo) builds stay off: a translation unit should need no more than ~2.5 GB RAM to compile, and a unity build would sum them.
set(CMAKE_UNITY_BUILD OFF)

# --- Compiler Options ---
if(MSVC)
    # Define _CRT_SECURE_NO_WARNINGS to silence getenv/sprintf warnings globally
    # Define NOMINMAX to prevent Windows.h from defining min/max macros that conflict with std::min/std::max
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX)

    # /MP: several sources in one cl process, for Visual Studio's project builds (CXX only:
    # NVCC does not take it). cl only: clang-cl ignores it with a warning on every file. Ninja
    # starts one cl per source, where /MP does nothing (and a compiler cache, sccache, wants one
    # source a call).
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND CMAKE_GENERATOR MATCHES "Visual Studio")
        add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/MP>)
    endif()

    # /wd4251: Suppress "needs to have dll-interface" warning
    # /wd4996: Suppress "deprecated/unsafe" warnings (getenv, etc.)
    # /wd4244: Suppress "conversion from 'type1' to 'type2', possible loss of data"
    # /wd4267: Suppress "conversion from 'size_t' to 'type', possible loss of data"
    # /wd4018: Suppress "signed/unsigned mismatch"
    # /wd4101: Suppress "unreferenced local variable"
    # /wd4804: Suppress "unsafe use of type 'bool' in operation"
    # Note: We do NOT add /W3 manually as CMake adds it by default, and adding it again can cause D9025 warnings if targets override it.
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:/wd4251>
        $<$<COMPILE_LANGUAGE:CXX>:/wd4996>
        $<$<COMPILE_LANGUAGE:CXX>:/wd4244>
        $<$<COMPILE_LANGUAGE:CXX>:/wd4267>
        $<$<COMPILE_LANGUAGE:CXX>:/wd4018>
        $<$<COMPILE_LANGUAGE:CXX>:/wd4101>
        $<$<COMPILE_LANGUAGE:CXX>:/wd4804>
    )
    
    # Disable LTO in Debug/RelWithDebInfo to speed up linking
    # In Release, we keep it default (usually off unless requested)
endif()

# No floating-point contraction: a*b + c stays two roundings, as NumPy computes it. Clang
# contracts into FMA by default on ARM (macOS: sum([1e308, -1e308] * 10) gave inf where NumPy
# gives nan, and compositions of dot differed); results must not depend on the compiler.
# (MSVC does not contract without /fp:contract.) BLAS is a separate library and keeps its FMA.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
endif()

# NOTE: no global -march is added anywhere. SIMD is runtime-dispatched via cpuid,
# and the AVX2/AVX-512 kernels carry per-function __attribute__((target(...))).
# -march=native emitted native-ISA instructions throughout the TU, producing
# binaries that crash (illegal instruction) on older CPUs. Keep the baseline ISA
# for distribution safety.
if(MINGW)
    # MinGW's GNU assembler targets COFF, which needs -mbig-obj for large
    # translation units. Also set the Windows API target version. These flags are
    # MinGW-only: Linux/macOS GCC/Clang do not accept -mbig-obj.
    add_compile_options(-Wa,-mbig-obj)
    add_compile_definitions(_WIN32_WINNT=0x0A00)
endif()

# --- RPATH Settings ---
# Ensure installed binaries can find adjacent shared libraries (the BLAS)
if(APPLE)
    set(CMAKE_SKIP_BUILD_RPATH FALSE)
    set(CMAKE_BUILD_WITH_INSTALL_RPATH FALSE)
    set(CMAKE_INSTALL_RPATH "@loader_path")
    set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)
elseif(UNIX)
    set(CMAKE_SKIP_BUILD_RPATH FALSE)
    set(CMAKE_BUILD_WITH_INSTALL_RPATH FALSE)
    set(CMAKE_INSTALL_RPATH "$ORIGIN")
    set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)
    # Build-tree RUNPATHs relative to the library ($ORIGIN), not build/cpp's absolute path: the
    # extension copied into python/pycauset then loads what is beside it, never build/cpp's.
    set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)
endif()

# --- Dependencies ---

# 1. Python (Required for the extension)
# scikit-build-core sets Python_EXECUTABLE and other variables.
# We MUST use FindPython which is the modern module (not FindPythonLibs).
# We only need the Development.Module component for extension modules, 
# preventing GHA from failing when static libs (Development.Embed) are missing.
find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)

# 2. Pybind11 (Required), 2.x only as pyproject.toml pins it (the bindings do not build with 3.x:
# typing::Tuple return types). pip / scikit-build-core provides it; a manual build uses an
# installed 2.x or fetches 2.12.0, never an installed 3.x.
find_package(pybind11 2.12...<3 CONFIG)
if(NOT pybind11_FOUND)
    message(STATUS "pybind11 2.x not found (an installed 3.x is not used): fetching 2.12.0")
    include(FetchContent)
    FetchContent_Declare(
      pybind11
      URL https://github.com/pybind/pybind11/archive/refs/tags/v2.12.0.zip
    )
    FetchContent_MakeAvailable(pybind11)
endif()

# 3. Eigen (Required for advanced solvers)
# Eigen's own CMake never runs (an installed copy is used as is; a fetched one gets a hand-made
# target), so its documentation / tests / BLAS options have nothing to switch off.
include(FetchContent)
set(BUILD_TESTING OFF CACHE BOOL "Disable testing for dependencies")

# An installed Eigen 3.4 (e.g. Debian / Ubuntu libeigen3-dev) is used as is; otherwise the
# pinned 3.4.0 headers are fetched. Header-only either way.
find_package(Eigen3 3.4...<3.5 CONFIG QUIET)
if(Eigen3_FOUND)
  message(STATUS "Eigen ${Eigen3_VERSION}: installed copy")
else()
  FetchContent_Declare(
    Eigen3
    URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.zip
  )
  # FetchContent_MakeAvailable(Eigen3) would run Eigen's CMakeLists.txt, which creates conflicting targets
  FetchContent_GetProperties(Eigen3)
  if(NOT eigen3_POPULATED)
    FetchContent_Populate(Eigen3)
  endif()
  # The target by hand, bypassing Eigen's build system
  add_library(Eigen3::Eigen INTERFACE IMPORTED)
  target_include_directories(Eigen3::Eigen INTERFACE "${eigen3_SOURCE_DIR}")
endif()

# 3.5 BLAS / LAPACK: the official prebuilt OpenBLAS that NumPy and SciPy are built from, the
# `scipy-openblas64` Python package (ILP64, symbols `scipy_<name>64_`;
# include/pycauset/compute/cpu/Blas.hpp). pip installs it as a build requirement (pyproject.toml);
# for a manual CMake build: `pip install scipy-openblas64==<the pinned version>`. Wheels ship it
# (auditwheel / delocate / delvewheel copy it in). No OpenBLAS source build, no system OpenBLAS.
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c
            "import scipy_openblas64 as s; print(s.get_include_dir()); print(s.get_lib_dir()); print(s.get_library())"
    OUTPUT_VARIABLE _PYCAUSET_SOB_OUT
    RESULT_VARIABLE _PYCAUSET_SOB_RC
    OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT _PYCAUSET_SOB_RC EQUAL 0)
    message(FATAL_ERROR "scipy-openblas64 not found for ${Python_EXECUTABLE}: pip install scipy-openblas64 (see pyproject.toml for the version)")
endif()
string(REPLACE "\n" ";" _PYCAUSET_SOB_OUT "${_PYCAUSET_SOB_OUT}")
list(GET _PYCAUSET_SOB_OUT 1 PYCAUSET_BLAS_LIB_DIR)
list(GET _PYCAUSET_SOB_OUT 2 _PYCAUSET_SOB_NAME)
add_library(PyCausetBLAS SHARED IMPORTED)
if(WIN32)
    # The wheel's lib/ holds the import library and the DLL (Windows: to verify, ONE_OPENBLAS.md).
    set_target_properties(PyCausetBLAS PROPERTIES
        IMPORTED_IMPLIB "${PYCAUSET_BLAS_LIB_DIR}/${_PYCAUSET_SOB_NAME}.lib"
        IMPORTED_LOCATION "${PYCAUSET_BLAS_LIB_DIR}/${_PYCAUSET_SOB_NAME}.dll")
elseif(APPLE)
    set_target_properties(PyCausetBLAS PROPERTIES IMPORTED_LOCATION "${PYCAUSET_BLAS_LIB_DIR}/lib${_PYCAUSET_SOB_NAME}.dylib")
else()
    set_target_properties(PyCausetBLAS PROPERTIES IMPORTED_LOCATION "${PYCAUSET_BLAS_LIB_DIR}/lib${_PYCAUSET_SOB_NAME}.so")
endif()
message(STATUS "BLAS: scipy-openblas64 in ${PYCAUSET_BLAS_LIB_DIR}")

# 4. No OpenMP: the engine's parallel work runs on its own thread pool (core/ParallelUtils.hpp)
# and OpenBLAS's; `#pragma omp simd` needs only -fopenmp-simd (below). Eigen's own OpenMP
# parallelism is off (EIGEN_DONT_PARALLELIZE): its work here is small and would run on a third
# pool outside the thread budget.

# Spectra (header-only, MPL-2.0): ARPACK-style restarted Lanczos/Arnoldi eigensolvers
# on top of Eigen, used by eigvals_arnoldi. Use a system copy if present (e.g. Debian/Ubuntu
# libspectra-dev), otherwise fetch the pinned release headers. Only the headers are used;
# Spectra's own CMake (which would look for a system Eigen) is not run.
find_path(SPECTRA_INCLUDE_DIR NAMES Spectra/SymEigsSolver.h)
if(NOT SPECTRA_INCLUDE_DIR)
    include(FetchContent)
    FetchContent_Declare(
        spectra
        URL https://github.com/yixuan/spectra/archive/refs/tags/v1.0.1.zip
    )
    FetchContent_GetProperties(spectra)
    if(NOT spectra_POPULATED)
        FetchContent_Populate(spectra)
    endif()
    set(SPECTRA_INCLUDE_DIR "${spectra_SOURCE_DIR}/include")
endif()
message(STATUS "Spectra headers: ${SPECTRA_INCLUDE_DIR}")

# --- Source Files ---
set(PYCAUSET_SOURCES
    src/core/MemoryMapper.cpp
    src/core/BufferPool.cpp
    src/core/MemoryBudget.cpp
    src/core/MemoryGovernor.cpp
    src/core/DebugTrace.cpp
    src/core/ProcessState.cpp
    src/core/LongRun.cpp
    src/core/Operators.cpp
    src/core/ReadBound.cpp
    src/core/WorkCount.cpp
    src/core/MemoryPlan.cpp
    src/core/Destination.cpp
    src/core/WriteBehind.cpp
    src/core/ReadRoute.cpp
    src/core/StoredRows.cpp
    src/core/RangeWriter.cpp
    src/core/Stored.cpp
    src/core/ReadGate.cpp
    src/core/IoLedger.cpp
    src/core/IOAccelerator.cpp
    src/core/PersistentObject.cpp
    src/core/StorageUtils.cpp
    src/core/ParallelUtils.cpp
    src/core/PromotionResolver.cpp
    src/core/StructureResolver.cpp
    src/matrix/MatrixBase.cpp
    src/matrix/BlockMatrix.cpp
    src/matrix/DenseBitMatrix.cpp
    src/matrix/TriangularMatrix.cpp
    src/matrix/TriangularBitMatrix.cpp
    src/core/ObjectFactory.cpp
    src/vector/VectorBase.cpp
    src/vector/DenseVector.cpp
    src/compute/cpu/CpuSolver.cpp
    src/compute/cpu/CpuSolverMatvec.cpp
    src/compute/cpu/CpuMatvecPacked.cpp
    src/compute/cpu/CpuMatvecHalf.cpp
    src/compute/cpu/Popcount.cpp
    src/compute/cpu/CpuProductPanels.cpp
    src/compute/ooc/PanelProduct.cpp
    src/compute/ooc/TiledGemm.cpp
    src/compute/ooc/SlabLu.cpp
    src/order/StoredBits.cpp
    src/order/EmbeddedPoints.cpp
    src/order/Edges.cpp
    src/order/families/Products.cpp
    src/order/families/Counts.cpp
    src/order/families/Paths.cpp
    src/order/families/Ranks.cpp
    src/order/families/Reduction.cpp
    src/order/families/Sweeps.cpp
    src/order/families/Materialise.cpp
    src/order/families/Intervals.cpp
    src/order/families/Restriction.cpp
    src/order/families/Closure.cpp
    src/order/RelationMatrix.cpp
    src/compute/cpu/CpuMatmul.cpp
    src/compute/cpu/BlasGuard.cpp
    src/compute/cpu/BlasSpin.cpp
    src/compute/cpu/CpuIterative.cpp
    src/compute/cpu/CpuBlockKrylov.cpp
    src/compute/cpu/CpuLinalg.cpp
    src/compute/cpu/CpuMatrixFunctions.cpp
    src/compute/cpu/WorkEstimate.cpp
    src/math/Determinant.cpp
    src/math/ElementwiseMath.cpp
    src/math/ElementwisePredicates.cpp
    src/math/ElementwiseTranscendental.cpp
    src/math/BinaryFunctions.cpp
    src/math/StreamWalksInt.cpp
    src/math/StreamWalksUInt.cpp
    src/math/StreamWalksReal.cpp
    src/math/StreamWalksComplex.cpp
    src/math/ValuesInt.cpp
    src/math/ValuesUInt.cpp
    src/math/ValuesReal.cpp
    src/math/ValuesComplex.cpp
    src/math/LinearAlgebra.cpp
    src/math/BlockOps.cpp
    src/math/Elementwise.cpp
    src/math/VectorProducts.cpp
    src/math/MatVec.cpp
    src/math/Kron.cpp
    src/math/Decompositions.cpp
    src/math/MatrixFunctions.cpp
    src/math/ScalarOps.cpp
    src/math/EntryPlan.cpp
    src/math/ZipArithmetic.cpp
    src/math/ZipCompare.cpp
    src/math/ZipBitwise.cpp
    src/math/ZipDivision.cpp
    src/math/ZipShiftPower.cpp
    src/math/ZipExtremum.cpp
    src/math/ZipFloatFunctions.cpp
    src/math/ElementwiseParams.cpp
    src/math/Select.cpp
    src/math/Conversions.cpp
    src/math/Load.cpp
    src/math/StructureChecks.cpp
    src/math/Gather.cpp
    src/math/Bitwise.cpp
    src/math/Compare.cpp
    src/math/VectorOps.cpp
    src/math/Reductions.cpp
    src/math/ReductionsAxis.cpp
    src/math/Scans.cpp
    src/math/ReduceInt8.cpp
    src/math/ReduceInt16.cpp
    src/math/ReduceInt32.cpp
    src/math/ReduceInt64.cpp
    src/math/ReduceUInt8.cpp
    src/math/ReduceUInt16.cpp
    src/math/ReduceUInt32.cpp
    src/math/ReduceUInt64.cpp
    src/math/ReduceFloat32.cpp
    src/math/ReduceFloat64.cpp
    src/math/ReduceComplex64.cpp
    src/math/ReduceComplex128.cpp
    src/math/ValueBounds.cpp
    src/math/CausalMatrix.cpp
    src/causet/Spacetime.cpp
    src/causet/Sprinkler.cpp
)

# The engine core: an object library, compiled once and linked into the extension module (and
# into the C++ tests), so the package is one native module beside the BLAS. As its own shared
# library the core exported every symbol for the module (WINDOWS_EXPORT_ALL_SYMBOLS: ~28,500
# names of ~210 characters, 5.7 MB of names, for the ~180 the module calls) and kept every
# exported function; the module exported its ~15,800 too. Windows, VS 2022 Release: module and
# core 5.2 + 19.5 MB -> one module of 13.8 MB, link times unchanged (Build System.md). An object
# library, not a static one: every object is linked, as with the shared library.
add_library(pycauset_core OBJECT ${PYCAUSET_SOURCES})
target_include_directories(pycauset_core PUBLIC include)
target_include_directories(pycauset_core SYSTEM PRIVATE ${SPECTRA_INCLUDE_DIR})

target_link_libraries(pycauset_core PUBLIC PyCausetBLAS PRIVATE Eigen3::Eigen)
target_compile_definitions(pycauset_core PRIVATE EIGEN_DONT_PARALLELIZE)
# Warnings as errors for the engine's own sources: clean under GCC 13 with
# -Wall -Wextra (unused parameters aside). Off by default; the Linux CI job turns it on.
option(PYCAUSET_WERROR "Compile the engine core and the bindings with -Wall -Wextra -Werror" OFF)
if(PYCAUSET_WERROR AND (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang"))
    target_compile_options(pycauset_core PRIVATE -Wall -Wextra -Wno-unused-parameter -Werror)
endif()
# `#pragma omp simd` without the OpenMP runtime (there is none, section 4): the
# packed matvec's fused loop vectorises only through it.
# clang-cl (Clang with the MSVC driver) takes GCC options through /clang: (it ignored -fopenmp-simd).
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    target_compile_options(pycauset_core PRIVATE /clang:-fopenmp-simd)
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(pycauset_core PRIVATE -fopenmp-simd)
    # GCC's inlining may grow a unit by 40% of its size. Units that no longer compile the value
    # reader's constructor (Values.hpp) are smaller, and their row loops lost inlined helpers to
    # that limit: 60% gives them back (documentation/internals/Build System.md).
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        target_compile_options(pycauset_core PRIVATE --param=inline-unit-growth=60)
    endif()
endif()
set_property(TARGET pycauset_core PROPERTY POSITION_INDEPENDENT_CODE ON)
# Hidden on Linux like the module's own code (below): nothing of the engine is exported.
set_target_properties(pycauset_core PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)


if(MSVC)
    target_compile_options(pycauset_core PRIVATE /bigobj)
endif()

# --- Extension Module ---
# Note: The module name must match what is defined in PYBIND11_MODULE in bindings.cpp (which is "_pycauset")
python_add_library(_pycauset MODULE
    src/bindings.cpp
    src/bindings/bind_core.cpp
    src/bindings/bind_persistence.cpp
    src/bindings/bind_diagnostics.cpp
    src/bindings/bind_matrix.cpp
    src/bindings/bind_block.cpp
    src/bindings/bind_vector.cpp
    src/bindings/matrix_indexing.cpp
    src/bindings/bind_math.cpp
    src/bindings/bind_causet.cpp
    src/bindings/bind_order.cpp
)

# Include directories
target_include_directories(_pycauset PRIVATE include)

# Link libraries
# The core's objects are linked in (and the BLAS with them, a public dependency of the core).
# The bindings include no Eigen header: Eigen is the core's private dependency alone.
target_link_libraries(_pycauset PRIVATE pybind11::module pycauset_core)
# Linux: the module exports PyInit__pycauset alone. Hidden visibility, as pybind11_add_module sets
# it (python_add_library does not), and a version script for what the compiler still marks
# default: the standard library's template instances, a manylinux build's libstdc++_nonshared.
set_target_properties(_pycauset PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
if(UNIX AND NOT APPLE)
    target_link_options(_pycauset PRIVATE "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/cmake/module_exports.map")
    set_property(TARGET _pycauset APPEND PROPERTY LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/module_exports.map")
endif()


# Explicit RUNPATHs on Linux: $ORIGIN (the extension finds the BLAS beside it) and the
# scipy-openblas64 package's directory (a development build; a wheel's repair step copies the
# library in and rewrites this). CMake's link-path RUNPATH had empty entries, which the loader
# reads as the current directory: a library of a dependency's name there was loaded.
if(UNIX AND NOT APPLE)
    set(_PYCAUSET_RPATH "$ORIGIN" "${PYCAUSET_BLAS_LIB_DIR}")
    set_target_properties(_pycauset PROPERTIES
        BUILD_WITH_INSTALL_RPATH TRUE
        INSTALL_RPATH "${_PYCAUSET_RPATH}"
        INSTALL_RPATH_USE_LINK_PATH FALSE)
endif()

if(MSVC)
    target_compile_options(_pycauset PRIVATE /bigobj)
endif()

# The bindings under the same warnings as the core; pybind11's headers are system
# includes and stay out of it.
if(PYCAUSET_WERROR AND (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang"))
    target_compile_options(_pycauset PRIVATE -Wall -Wextra -Wno-unused-parameter -Werror)
endif()


# --- Installation ---
# The extension module (the core is linked into it) into the python package directory.
install(TARGETS _pycauset DESTINATION pycauset)
# Windows: scipy-openblas64 is a build requirement only, so a source install (pip install .,
# the CI test job) had no OpenBLAS DLL at run time ("DLL load failed while importing
# _pycauset"). It ships in pycauset/libs, a directory the package adds to the DLL search path
# (_internal/context.py). Wheels: the repair step leaves this copy as it is (repair_windows_wheel.py).
if(WIN32)
    install(FILES "${PYCAUSET_BLAS_LIB_DIR}/${_PYCAUSET_SOB_NAME}.dll" DESTINATION pycauset/libs)
elseif(APPLE)
    # The same on macOS (not tested here: check the dylib's install name, `otool -D`, resolves
    # through @loader_path; the Windows run's notes,
    # `git show cdc4319:review/WINDOWS_RUN.md` §6).
    install(FILES "${PYCAUSET_BLAS_LIB_DIR}/lib${_PYCAUSET_SOB_NAME}.dylib" DESTINATION pycauset)
else()
    # Linux: the RUNPATH's second entry is the build environment's scipy-openblas64, which pip's
    # isolated build deletes; a source install then failed to import. The library (its soname is
    # its file name) ships beside the extension, found through $ORIGIN. A wheel's auditwheel repair
    # finds it inside the wheel and leaves it.
    install(FILES "${PYCAUSET_BLAS_LIB_DIR}/lib${_PYCAUSET_SOB_NAME}.so" DESTINATION pycauset)
endif()

# --- Testing (Only if explicitly requested or not a pip build) ---
option(BUILD_TESTS "Build tests" OFF)
if(BUILD_TESTS)
    enable_testing()
    include(FetchContent)
    FetchContent_Declare(
      googletest
      URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)
    # googletest 1.14 builds with -Werror and trips Clang 21+'s -Wcharacter-conversion
    # (gtest-printers.h); older Clang does not know the warning.
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        foreach(_gt gtest gtest_main)
            if(TARGET ${_gt})
                target_compile_options(${_gt} PRIVATE -Wno-unknown-warning-option -Wno-character-conversion)
            endif()
        endforeach()
    endif()

    # The C++ tests link the core's objects through a static archive, so each test takes only the
    # objects it uses (linked to the object library, every test would carry the whole engine and
    # its debug information).
    add_library(pycauset_core_tests STATIC $<TARGET_OBJECTS:pycauset_core>)
    target_include_directories(pycauset_core_tests PUBLIC include)
    target_link_libraries(pycauset_core_tests PUBLIC PyCausetBLAS)

    # Memory Governor Tests
    add_executable(test_memory_governor tests/test_memory_governor.cpp)
    target_include_directories(test_memory_governor PRIVATE include)
    target_link_libraries(test_memory_governor PRIVATE GTest::gtest_main pycauset_core_tests)
    add_test(NAME MemoryGovernorTests COMMAND test_memory_governor)

    # IO Accelerator Tests
    add_executable(test_io_accelerator tests/test_io_accelerator.cpp)
    target_include_directories(test_io_accelerator PRIVATE include)
    target_link_libraries(test_io_accelerator PRIVATE GTest::gtest_main pycauset_core_tests)
    add_test(NAME IOAcceleratorTests COMMAND test_io_accelerator)

    # io::Stored: every piece shape over every kind of stored rows, in RAM and explicit
    add_executable(test_stored tests/test_stored.cpp)
    target_include_directories(test_stored PRIVATE include)
    target_link_libraries(test_stored PRIVATE GTest::gtest_main pycauset_core_tests)
    add_test(NAME StoredTests COMMAND test_stored)
    # A matrix or a line held in memory for a routine, and what a BLAS routine may be handed
    add_executable(test_in_memory tests/test_in_memory.cpp)
    target_include_directories(test_in_memory PRIVATE include)
    target_link_libraries(test_in_memory PRIVATE GTest::gtest_main pycauset_core_tests)
    add_test(NAME InMemoryTests COMMAND test_in_memory)
    # The write sink's bound (any piece order within it)
    add_executable(test_range_writer tests/test_range_writer.cpp)
    target_include_directories(test_range_writer PRIVATE include)
    target_link_libraries(test_range_writer PRIVATE GTest::gtest_main pycauset_core_tests)
    add_test(NAME RangeWriterTests COMMAND test_range_writer)

    # CoW Tests
    add_executable(test_cow tests/test_cow.cpp)
    target_include_directories(test_cow PRIVATE include)
    target_link_libraries(test_cow PRIVATE GTest::gtest_main pycauset_core_tests)
    add_test(NAME CoWTests COMMAND test_cow)

    # ThreadPool / ParallelFor (nesting, exceptions)
    add_executable(test_parallel_utils tests/test_parallel_utils.cpp)
    target_include_directories(test_parallel_utils PRIVATE include)
    target_link_libraries(test_parallel_utils PRIVATE GTest::gtest_main pycauset_core_tests)
    add_test(NAME ParallelUtilsTests COMMAND test_parallel_utils)
    set_tests_properties(ParallelUtilsTests PROPERTIES TIMEOUT 60)

    # The access planner's layouts (math/Access.hpp) against the classes' get(): packed triangles
    # (bits too) read their zeros, the symmetric family its mirror.
    add_executable(test_access_layout tests/test_access_layout.cpp)
    target_include_directories(test_access_layout PRIVATE include)
    target_link_libraries(test_access_layout PRIVATE GTest::gtest_main pycauset_core_tests)
    add_test(NAME AccessLayoutTests COMMAND test_access_layout)

    add_executable(test_stored_rows tests/test_stored_rows.cpp)
    target_include_directories(test_stored_rows PRIVATE include)
    target_link_libraries(test_stored_rows PRIVATE GTest::gtest_main pycauset_core_tests)
    add_test(NAME StoredRowsTests COMMAND test_stored_rows)

    # The dtype rulebook (math/DtypeRules.hpp), header-only: every entry once per dtype.
    add_executable(test_dtype_rules tests/test_dtype_rules.cpp)
    target_include_directories(test_dtype_rules PRIVATE include)
    target_link_libraries(test_dtype_rules PRIVATE GTest::gtest_main)
    add_test(NAME DtypeRulesTests COMMAND test_dtype_rules)

    # The portable 128-bit integers (core/Int128.hpp), header-only: against __int128 where the
    # compiler has it. Not linked with the core (it selects the portable type in this file only).
    add_executable(test_int128 tests/test_int128.cpp)
    target_include_directories(test_int128 PRIVATE include)
    target_link_libraries(test_int128 PRIVATE GTest::gtest_main)
    add_test(NAME Int128Tests COMMAND test_int128)
    set_tests_properties(Int128Tests PROPERTIES TIMEOUT 120)

endif()

