# Internals

How PyCauset is built and how to work on it. For contributors and for users who want to know
what happens under a call.

## Start here

1. `CLAUDE.md` (repository root): the short version and the rules that are easy to break;
   `documentation/dev/R2.md` (the plan for Release 2: it governs) and `documentation/dev/README.md`
   for the rest of the developer records (bug catalog, design records, the operation atlas).
2. **[[internals/Architecture|Architecture: the engine map]]**: the one entry point. Every
   component as a box, which routines go through which shared layer, every file and where to
   read more. Its chapters go one level down, one area each:
   [[internals/engine-map/Python package|Python package]], [[internals/engine-map/Bindings|Bindings]],
   [[internals/engine-map/Element-wise, reductions and shapes|Element-wise, reductions and shapes]],
   [[internals/engine-map/Memory and IO|Memory and I/O]], [[internals/engine-map/Linear algebra|Linear algebra]],
   [[internals/engine-map/Order layer and causal sets|Order layer and causal sets]],
   [[internals/engine-map/Objects, lazy and derived values|Objects, lazy and derived values]],
   [[internals/engine-map/Runtime and verification|Runtime and verification]]. The pages below go
   deeper on one box each.
3. **[[project/protocols/Adding Operations|Adding Operations]]** and
   **[[project/protocols/Adding Types|Adding Types]]**: the procedures for changing the
   engine; **[[internals/Order Layer|Order Layer]]** ("Extending it") for causal-set code.

## How it works

*   **[[internals/Compute Architecture|Compute Architecture]]**: how an operation reaches a CPU kernel: the entry function, the kernel files, LAPACK, parallelism.
*   **[[internals/DType System|DType System]]**: scalar kinds, promotion rules, complex representation, overflow.
*   **[[internals/Memory and Data|Memory & Data]]**: tiered storage, the Memory Governor, the IO Accelerator, the object hierarchy.
*   **[[internals/Storage Semantics|Storage Semantics]]** and **[[internals/PyCauset Container Format|Container Format]]**: copy-on-write storage and the `.pycauset` file.
*   **[[internals/Out of Core|Out of Core]]**: kernels on memory-mapped storage, write-behind, the resident part of a large file.
*   **[[internals/Order Layer|Order Layer]]**: how a causal set holds its order (points, bits, edges) and answers questions about it through one shared form, the tile.
*   **[[internals/Algorithms|Algorithms]]**: the solvers and how they are called.
*   **[[internals/Block Matrices|Block Matrices]]**: the `BlockMatrix` engine class.
*   **[[internals/engine-map/Python package|Python package]]** (the map's chapter) and **[[internals/Bindings & Dispatch|Bindings & Dispatch]]**: the Python layer and the pybind11 bindings.
*   **[[internals/Square-only Assumptions|Square-only Assumptions]]**: where square shapes are required.

## Working on it

*   **[[internals/Build System|Build System]]**, **[[internals/Testing & Benchmarks|Testing & Benchmarks]]**.
*   **[[internals/Warnings & Exceptions|Warnings & Exceptions]]**: when the engine warns and when it raises.
*   **[[internals/Repository Hygiene|Repository Hygiene]]**, **[[internals/MACOS_WHEEL_PORTABILITY|macOS wheel portability]]**.
*   **[[project/protocols/Release Process|Release Process]]**.
