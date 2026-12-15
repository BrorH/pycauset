# Two dtype tiers (design, session 13)

Maintainer decision, 2026-12-03 (R1.md §2). Status: the storage tier is shipped for storage,
conversions and the fast-tier operations. Migration steps 4 (reductions) and 6 (view readers,
scalar half paths, F16C kernels) are left for after R1. R2 (maintainer, 2026-12-15: native
uint8/16/32 first): uint8, uint16 and uint32 are compute types for results stored in them
(`promotion::compute_dtype_for`, `values::is_compute_v`); the widening below remains for
uint64, float results and unknown value ranges.

Still naming a storage-tier element type in kernels:
- `half_scalar_dense_t`, `half_scalar_rows_t`, `half_scalar_diag_t` and the half-result branch
  of `scalar_op_compute_raw` in `src/math/ScalarOps.cpp`;
- the `float16_t` / `complex_half` branches of the sums, products and min / max in
  `src/math/Reductions.cpp`;
- the half readers in `src/math/ViewReadKernels.hpp` (`halves_to_floats`, the F16C span reads).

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

## How it works (as built)
1. **Conversions** (`convert`, Conversions.cpp): typed, structure-keeping conversions exist only
   between each storage dtype and its compute dtype (the scalar kernel units keep exactly these
   pairs: `PYCAUSET_TRY_WIDENING` in the int16 / int32 / int64 units, the compute-type entries
   in the uint units). Any other pair with an unsigned end goes through the compute dtypes. The
   integer casts are modular (NumPy's `astype`), so the detour gives the same values; a uint64
   source from 2^63 into a float dtype takes the generic bulk path instead.
2. **Operation entries**: an operation with a storage-tier operand or result widens the
   operands (`convert` to the compute dtype, structure kept), runs in the fast tier and
   narrows the result to the dtype the rules give for the original dtypes (NumPy's rule,
   widened by value bounds). Scalar ops: `storage_tier_scalar` / `negate_compute`
   (ScalarOps.cpp); element-wise: the top of `elementwise_entry` (LinearAlgebra.cpp).
3. **Kernels** drop the storage-tier types from their dispatch lists. Anything that still
   arrives (an entry not migrated yet) takes the family's generic bulk path: correct, dense,
   slower. The atlas checks values and dtypes; the class tests (`test_lazy_contract`,
   `test_structured_results_keep_structure_for_every_dtype`) check that structures are kept.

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
1. ~~Scalar ops~~ (session 13): unsigned sources and results; core DLL 105 -> 86.5 MB.
2. ~~Element-wise + - * /~~ (session 13): storage-tier operands widened and results computed in
   the compute dtype; the complex32 element-wise kernels (155 lines) removed; packed half casts
   (`packed_cast`, Conversions.cpp) keep float16 / complex32 classes. Core DLL 81.9 MB.
   uint64 from 2^63: the existing exact loops (`checked_int64_scalar` / `_elementwise`), so only
   results no 64-bit type holds raise (stricter than needed: the maintainer allowed raising).
3. ~~Comparisons and bitwise~~ (session 13): storage-tier operands compare in their compute
   dtype at `compare`'s entry (uint64 from 2^63 stays: the general kernel reads it as uint64,
   and the matrix-vs-scalar path keeps uint64); bitwise `& | ^ ~` widen unsigned operands and
   narrow the result (modular casts: exact for every value). Core DLL 81.9 -> 72.9 MB.
4. Reductions and extremes (Reductions.cpp). Note: `extremes` must keep uint64 (value bounds
   read it to decide whether a uint64 can be widened).
5. matvec / vecmat / matmul / dot (LinearAlgebra.cpp, CpuMatmul.cpp, CpuSolverMatvec.cpp).
6. View readers (ViewRead*) and float16 / complex32 (their half paths in ScalarOps.cpp and the
   F16C kernels).
After each: the core DLL's size and the summed object sizes (deterministic; per-unit compile
times in a parallel build are too noisy to compare), recorded in LOG.md.
Linear algebra needs nothing: it already converts to the four LAPACK dtypes.

## Done when
No kernel, dispatch case or template instantiation names a storage-tier element type except
the converters, storage, element access and persistence; the atlas is green for all 16 dtypes;
the timing report is split by tier; R1.md §5 "Build" has its measured numbers.
