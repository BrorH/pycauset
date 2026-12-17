# Dtype branches outside the rulebook

An account of every compile-time type branch that `tools/check_dispatch.py` counts: where it is,
what it tests and what its arms do. Line numbers are those of the tree this page was last
updated with (2026-12-17, count 26). When a branch is added, removed or moved, update its row
and the summary in the same commit.

## What is counted and why these stay

`tools/check_dispatch.py` counts every `if constexpr (...)` whose condition names a type trait
(`is_same_v`, `is_integral_v`, `is_floating_point_v`, `is_signed_v`, `is_unsigned_v`,
`is_arithmetic_v`, `is_complex`, `is_std_complex_v`, `float16_t`, `complex_half`) in `src/` and
`include/`, outside the six home files (`DtypeRules.hpp`, `ScalarUtils.hpp`, `Values.hpp`,
`ViewValue.hpp`, `DTypeDispatch.hpp`, `ClassQuestions.hpp`). The count is 26 (`type_branches` in
`tools/dispatch_baseline.json`).

The design (`include/pycauset/math/DtypeRules.hpp`, `design/OPERATOR_LAYER.md` section 3.6) is
that a kernel asks `rules::Rules<T>` for anything that differs by dtype. The branches below are
the exceptions. Most of them stay by decision: they pick a different fast kernel, BLAS or LAPACK
routine, SIMD lane type or exact accumulator, and each was measured. A test of a matrix class is
not a dtype question: it asks `cls::kind_v<Src>` (core/ClassQuestions.hpp), the static type's
class kind (the bit storage classes are kinds of their own), and is not counted.

A branch whose arms do unrelated work for a fixed set of value types is written as overloads
instead (one function per type, chosen by the argument: `derive_scalar` per cached value kind in
`DerivedAlgebra.hpp`, `pow_value`, `magnitude`, `finite_value`, `divide_by_pivot`, `real_squares`,
`diag_round_to` / `diag_product` in `LinearAlgebra.cpp`, `widened_bit_view` in `ValueBounds.cpp`, `int128`'s
`operator bool`).

Three facts about the checker that matter when reading the tables:

- Its pattern `is_complex` also matches `rules::Rules<T>::is_complex` and
  `is_complex_storage_v`. A complex test that asks the rulebook is not counted only when it is
  spelled `rules::Rules<T>::kind == rules::Kind::Complex`, or `!rules::Rules<T>::is_real` where
  the types are floats only, or replaced by a rulebook function (`conj`, `isfinite`).
- It sees only trait names inside the condition. A branch on a named constant is not counted
  (`kComplex` in `BitClosureMatrix.hpp` lines 184, 213, 236, 279; `kDirect` in
  `MapFamily.hpp`; `kC` in `CpuMatvecHalf.cpp`), nor is a `std::conditional_t` on a trait.
- A condition that mixes a rulebook member with a trait is counted for the trait
  (`Reductions.cpp:597`, `ZipFamily.hpp:280`).

## Summary

| Category | Count | Reason |
| --- | --- | --- |
| Kernel choice: complex | 10 | Complex types run a different routine or formula (LAPACK calling convention, BLAS conj ops, split real / imaginary SIMD, NumPy's complex formulas). |
| Kernel choice: precision / SIMD lanes | 7 | float32 and float64 take different lane types, BLAS routines, rounding steps or accumulator types. |
| Half-precision storage | 2 | float16 / complex_float16 are stored only: converted in bulk (F16C) and rounded once. |
| Integer width / exactness | 5 | int64 / uint64 need 128-bit checked arithmetic; int32 accumulates in place; the 128-bit type's own conversions. |
| Other | 2 | Same-type copy shortcuts. |
| Total | 26 | |

## Kernel choice: complex (10)

| Location | Condition | What the arms do |
| --- | --- | --- |
| `src/compute/cpu/CpuLinalg.cpp:209` | `is_complex_v<T>` | LAPACK `?geev`: the complex routine returns complex eigenvalues directly; the real one returns `wr` / `wi` and packs conjugate eigenvector pairs in adjacent real columns, which are unpacked. |
| `src/compute/cpu/CpuMatmul.cpp:388` | `T` is complex64 or complex128 | Dense complex product: a conjugated operand becomes BLAS's `ConjNoTrans` / `ConjTrans` op in `?gemm` and contributes conj(its factor); no operand is written out. |
| `src/compute/cpu/CpuMatmul.cpp:740` | `T` is float32 or float64 | `triangular_gemm`: real blocks call `?gemm` plainly; complex blocks pass the operands' conjugation as BLAS conj ops. |
| `src/compute/cpu/CpuMatmul.cpp:837` | `T` is complex64 or complex128 | Complex triangles always take `triangular_gemm` (the row kernel without SIMD ran at 0.6x NumPy) and conjugate factors; real triangles fall back to the row-axpy kernel below n = 128 or above 2 GiB of scratch. |
| `src/compute/cpu/CpuSolverMatvec.cpp:203` | `is_std_complex_v<W>` | Diagonal matvec: a complex diagonal times a complex x is compiled only for the complex128 result; a real diagonal scales x's parts (the complex product added 0 * inf). |
| `src/compute/cpu/CpuMatvecPacked.cpp:275` | `is_std_complex_v<W>` | The view applied to (A_raw x): complex results multiply by the factor or its conjugate; real results by the factor's real part. |
| `src/compute/cpu/CpuMatvecPacked.cpp:317` | `is_std_complex_v<W>` | Packed matvec: only complex element types have Hermitian and skew-Hermitian classes (scatter with conjugation); real types return false for them. |
| `src/compute/cpu/CpuMatvecPacked.cpp:363` | `is_std_complex_v<V>` | The mirror of a scattered value: a complex value's imaginary part times `cs` (-1 for a Hermitian mirror); a real value unchanged. |
| `src/compute/cpu/CpuMatvecPacked.cpp:394` | `is_std_complex_v<W>` | Four-row fused gather / scatter: complex takes `fused4_complex` on split real and imaginary parts; real takes `fused4_real`. |
| `src/math/ElementwiseMath.cpp:198` | `Rules<C>::is_complex` | The math functor calls `complex_fn<F>` (branch cuts, NumPy's complex definitions) for complex, `real_fn<F>` for real floats, `int_fn<F>` for integers (a rulebook question, counted for the spelling `is_complex`). |

## Kernel choice: precision / SIMD lanes (7)

| Location | Condition | What the arms do |
| --- | --- | --- |
| `src/compute/cpu/CpuMatvecPacked.cpp:241` | `R` is float | MSVC lane build of `fused4_complex`: float parts take `AvxF` / `Sse2F` lanes (chosen at run time). |
| `src/compute/cpu/CpuMatvecPacked.cpp:243` | `R` is double | The same kernel on `AvxD` / `Sse2D` lanes; any other type falls to the scalar `fused4_complex`. |
| `src/math/Reductions.cpp:472` | `T` is float | MSVC lane build of the min / max span: float takes `minmax_lanes::AvxF` / `Sse2F` (MSVC leaves float min / max reductions scalar). |
| `src/math/Reductions.cpp:474` | `T` is double | The same scan on `AvxD` / `Sse2D` lanes; integers fall to the `omp simd` span. |
| `src/math/Reductions.cpp:597` | `Rules<T>::is_float` and `Rules<T>::Wide` is `W` | Picks the result vector dtype whose accumulation type is `W` (double or complex128 sums), rounding each sum once into `T`. |
| `src/math/VectorProducts.cpp:368` | `C` is `complex<double>` | Complex dot: complex128 calls `cblas_zdotu` / `zdotc` per block (the plain loop ran at 0.35x NumPy); complex64 accumulates the parts in double in a loop. |
| `src/math/ZipFamily.hpp:280` | `Rules<C>::is_real` and `Out` is `C` | A float / double zip with a same-type result runs the AVX2-compiled copy of the span loop when the CPU has AVX2 (GCC / Clang only; 5-10% at 2^22). |

## Half-precision storage (2)

| Location | Condition | What the arms do |
| --- | --- | --- |
| `src/math/Gather.cpp:412` | `R` is `T` | Row gather: every dtype but the halves is read in its own type and a contiguous column run is a `memcpy`; halves are read wide (`wide_t<T>`) and narrowed per element. |
| `src/math/VectorOps.cpp:299` | `T` is `float16_t` or `complex_half` | `diagonal_of`: the wide values are rounded to float then to halves in bulk (`floats_to_halves`); other dtypes cast per element. |

## Integer width / exactness (5)

| Location | Condition | What the arms do |
| --- | --- | --- |
| `src/compute/cpu/CpuMatmul.cpp:996` | `O` is not `int32_t` | Path-count kernel: an int8 / int16 result needs an int32 row buffer; an int32 result does not. |
| `src/compute/cpu/CpuMatmul.cpp:1001` | `O` is `int32_t` | The int32 accumulator is the result row itself (in place) or the buffer. |
| `src/compute/cpu/CpuMatmul.cpp:1017` | `O` is not `int32_t` | The buffer is narrowed into the int8 / int16 result (a count is at most n - 2, so it fits by the value bounds). |
| `src/math/ElementwiseMath.cpp:156` | `T` is `uint64_t` | Integer abs: uint64 holds abs(int64) values cast modulo 2^64, so a value with the top bit set is negated; other unsigned types return x, signed ones negate when negative. |
| `include/pycauset/core/Int128.hpp:178` | `is_signed_v<I>` | `int128` from an integer: a signed source sign-extends into the high word; an unsigned one zero-fills. |

## Other (2)

| Location | Condition | What the arms do |
| --- | --- | --- |
| `src/compute/cpu/CpuKernelsCommon.hpp:236` | `T` is `U` | Same-type shortcut: an unscaled double operand read as double is a `memcpy` (or a strided copy); other operand types convert per element through double. |
| `src/math/VectorOps.cpp:276` | `T` is `W` or complex64 | `diagonal_of`: when the diagonal reader's type is the dtype (int64, float64, complex128, complex64) it writes straight into the result; other dtypes read wide into a buffer and narrow. |

## Moving a test to the rulebook

A test moves when an existing member of `rules::Rules<T>` (`is_bool`, `is_int`, `is_real`,
`is_float`, `kind`) or `rules::is_blas_v<T>` has the same value for every type the template is
instantiated with, or when a rulebook function (`conj`, `isfinite`, `from_complex`, `mul`) does
what both arms do. Read the instantiation set from the callers first: `Rules<T>::is_real` and
`Rules<T>::is_float` are true for `float16_t`, and `kind == Kind::Complex` is true for
`complex_half`, where `std::is_floating_point_v` and a test against `std::complex<double>` are
false. Write a complex test as `rules::Rules<T>::kind == rules::Kind::Complex` (the checker's
`is_complex` pattern matches the member of that name), then lower the baseline with
`python tools/check_dispatch.py --update` and remove the row here.
