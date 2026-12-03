# Two dtype tiers (design, session 13)

Maintainer decision, 2026-12-03 (R1.md §2). Status: design; migration not started.

## Why
A kernel family is a template instantiated per result dtype, and inside it per source dtype
and structure. The clean MSVC build is 4,604 CPU-seconds and a 105 MB core DLL; the heaviest
units are exactly those per-dtype instantiations (ScalarKernels*, Compare*Scalar*,
CpuElementwise*, ViewRead*: 85-115 s each). Six of the sixteen dtypes (unsigned integers,
float16, complex32) are rare in causal-set work, and the speed work of sessions 11-12 spent
much of its time on them. They stay supported and correct; they stop having kernels.

## The rule
- **Fast tier** F = bool, int8, int16, int32, int64, float32, float64, complex64, complex128:
  kernels, the speed gate.
- **Storage tier** S = uint8, uint16, uint32, uint64, float16, complex32: storage, readers and
  converters only. Each has a compute type c(s): uint8 -> int16, uint16 -> int32,
  uint32 -> int64, uint64 -> int64 (see below), float16 -> float32, complex32 -> complex64.
- **Nothing the user sees changes** except speed: result dtypes (NumPy's rule, value bounds),
  classes, values and warnings stay what the atlas records today.

## Where it happens: one normaliser step
At each operation entry, after the result dtype r is resolved and before the structure rules:
1. every operand of a storage-tier dtype s is converted to c(s), structure kept
   (`convert(x, c(s), Keep::Structure)`: one pass, O(stored));
2. if r is storage tier, the operation runs with result dtype c(r), and the result is
   narrowed to r (`convert(result, r, Keep::Structure)`), the result's value bounds carried
   over.
Kernels, the dispatch switches (`case DataType::UINT8: ...`) and the per-dtype units then drop
the storage-tier types. The converters stay (they are one-to-one, not pairs): `convert` to and
from each storage type, `read_wide`, export / import, persistence, element access.

## Exactness
- **Integers:** uint8/16/32 fit in the wider signed type exactly. The narrowing at the end is
  exact because r was chosen (NumPy's rule widened by value bounds) to hold the result.
- **float16 / complex32:** + - * / computed in float32 and rounded once to float16 give the
  correctly rounded float16 result (float32 has 24 bits >= 2 x 11 + 2: double rounding is
  harmless), which is also how NumPy computes float16 arithmetic. Reductions and products
  accumulate in float32 already. The atlas compares every cell; a cell that changes is a
  finding, not an accepted difference.
- **uint64:** int64 holds it when its value bounds are below 2^63 (known exactly: extremes are
  a cached, exact reduction). **Maintainer, 2026-12-03:** arithmetic (+ - * @, sums, products)
  on uint64 data with a value >= 2^63 raises `OverflowError` with the advice to cast to
  float64; storage, load / save, export, conversion and comparisons still work.

## Migration (each step gated: atlas 0 wrong, suites green, fast-tier timing no slower)
1. Scalar ops (ScalarKernels*: four uint units go; the float16 / complex32 paths in the others).
2. Element-wise + - * / (CpuElementwise*).
3. Comparisons and bitwise (Compare*: source dtypes).
4. Reductions and extremes (Reductions.cpp).
5. matvec / vecmat / matmul / dot (LinearAlgebra.cpp, CpuMatmul.cpp, CpuSolverMatvec.cpp).
6. View readers (ViewRead*): drop the storage-tier template arguments that only kernels used.
After each: clean-build CPU seconds and DLL size (`.ninja_log`, the DLL), recorded in LOG.md.
Linear algebra needs nothing: it already converts to the four LAPACK dtypes.

## Done when
No kernel, dispatch case or template instantiation names a storage-tier element type except
the converters, storage, element access and persistence; the atlas is green for all 16 dtypes;
the timing report is split by tier; R1.md §5 "Build" has its measured numbers.
