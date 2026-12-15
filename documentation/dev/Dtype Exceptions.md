# Dtype branches outside the rulebook

An account of every compile-time type branch that `tools/check_dispatch.py` counts: where it is,
what it tests and what its arms do. Line numbers are those of the tree this page was last
updated with (2026-12-15, count 76). When a branch is added, removed or moved, update its row
and the summary in the same commit.

## What is counted and why these stay

`tools/check_dispatch.py` counts every `if constexpr (...)` whose condition names a type trait
(`is_same_v`, `is_integral_v`, `is_floating_point_v`, `is_signed_v`, `is_unsigned_v`,
`is_arithmetic_v`, `is_complex`, `is_std_complex_v`, `float16_t`, `complex_half`) in `src/` and
`include/`, outside the five home files (`DtypeRules.hpp`, `ScalarUtils.hpp`, `Values.hpp`,
`ViewValue.hpp`, `DTypeDispatch.hpp`). The count is 76 (`type_branches` in
`tools/dispatch_baseline.json`).

The design (`include/pycauset/math/DtypeRules.hpp`, `design/OPERATOR_LAYER.md` section 3.6) is
that a kernel asks `rules::Rules<T>` for anything that differs by dtype. The branches below are
the exceptions. Most of them stay by decision: they pick a different fast kernel, BLAS or LAPACK
routine, SIMD lane type or exact accumulator, and each was measured. 27 of the 76 do not ask a
dtype question at all (they test a matrix or vector class, or a cache value kind) and are
counted only because the test is spelled `is_same_v`. 2 are plain element-kind tests an existing
rulebook member answers; they are listed under "Could ask the rulebook" with the reason each is
still there.

Three facts about the checker that matter when reading the tables:

- Its pattern `is_complex` also matches `rules::Rules<T>::is_complex` and
  `is_complex_storage_v`. A complex test that asks the rulebook is not counted only when it is
  spelled `rules::Rules<T>::kind == rules::Kind::Complex`, or `!rules::Rules<T>::is_real` where
  the types are floats only, or replaced by a rulebook function (`conj`, `isfinite`).
- It sees only trait names inside the condition. A branch on a named constant is not counted
  (`kComplex` in `BitClosureMatrix.hpp` lines 184, 213, 236, 279; `kSelect` and `kDirect` in
  `MapFamily.hpp`; `kC` in `CpuSolverMatvec.cpp`), nor is a `std::conditional_t` on a trait.
- A condition that mixes a rulebook member with a trait is counted for the trait
  (`Reductions.cpp:596`, `ZipFamily.hpp:303`).

## Summary

| Category | Count | Reason |
| --- | --- | --- |
| Class dispatch | 27 | The test names a matrix class, vector class or cache value kind inside a visitor; no dtype is asked. |
| Kernel choice: complex | 15 | Complex types run a different routine or formula (LAPACK calling convention, BLAS conj ops, split real / imaginary SIMD, NumPy's complex formulas). |
| Kernel choice: precision / SIMD lanes | 12 | float32 and float64 take different lane types, BLAS routines, rounding steps or accumulator types. |
| Half-precision storage | 5 | float16 / complex_float16 are stored only: converted in bulk (F16C) and rounded once. |
| Integer width / exactness | 9 | int64 / uint64 need 128-bit checked arithmetic; int32 accumulates in place; the 128-bit type's own conversions. |
| Could ask the rulebook | 2 | A plain element-kind test with the same answer as an existing rulebook member for every instantiated type. |
| Other | 6 | Same-type copy shortcuts, classes that exist only for real cells, compute-type filters under `visit_dtype`. |
| Total | 76 | |

## Class dispatch (27)

These sit inside `visit_matrix` / `visit_vector` lambdas or class-generic readers, where the
static type of the operand is the class. `!std::is_same_v<In, bool>` in these conditions separates
the bit-packed class from the byte-per-element class of the same template (`DenseMatrix<bool>`,
`TriangularMatrix<bool>` are bit storage).

| Location | Condition | What the arms do |
| --- | --- | --- |
| `src/bindings/bind_matrix.cpp:100` | `M` is `TriangularMatrix<E>`, `E` not bool | Builds a `SymmetricMatrix<E>` from the triangle; every other class (the bit triangle included) raises `TypeError`. |
| `src/bindings/bind_vector.cpp:87` | `V` is `UnitVector` | A unit vector's element is read as a double (0 or 1) and returned as bool or int; other vectors read their typed element. |
| `src/bindings/bind_vector.cpp:111` | `V` is `UnitVector` | Folding a view factor into storage raises "read-only" for a unit vector; other vectors fold by element kind (rulebook tests follow). |
| `src/bindings/bind_vector.cpp:134` | `V` is `UnitVector` | Element assignment raises "read-only" for a unit vector; other vectors call `set`. |
| `src/bindings/bind_vector.cpp:204` | `V` is `UnitVector` | A gather from a unit vector goes element by element through the generic accessors; typed vectors gather from their own storage. |
| `src/compute/cpu/CpuSolverMatvec.cpp:538` | `M` is `DenseMatrix<In>` | Half-precision matvec dots a plain dense matrix in place (and takes the F16C column kernel when transposed); other classes copy a tile of rows first. |
| `src/math/ValueBounds.cpp:132` | `V` is `BitClosure<T>` | Rebuilds a widened closure (`BitClosure<U>`) or a widened cast view (`BitScaledMatrix<U>`, with its diagonal value and transposition). |
| `src/math/ViewReadKernels.hpp:59` | `Src` is `DenseMatrix<In>`, `In` not bool | A few long dense rows are read straight from storage in parallel spans (no operand-sized copy: 8 MB cost about 3 ms); other classes read tiles through `raw_rows`. |
| `src/math/ViewReadKernels.hpp:153` | `Src` is `DenseMatrix<In>`, `In` not bool | Diagonal read: a dense matrix is indexed by stride from its base pointer. |
| `src/math/ViewReadKernels.hpp:162` | `Src` is `TriangularMatrix<In>` (not bool) or `SymmetricMatrix<In>` | Diagonal read from packed rows by offset (trace of a 1024 triangle took 9.6 us through `get()`, NumPy 1.4). |
| `src/math/ViewReadKernels.hpp:169` | `Src` is `TriangularMatrix<In>` | A triangle may store no diagonal (`has_diagonal`); a symmetric class always does. |
| `src/math/ViewReadKernels.hpp:180` | `Src` is `TriangularMatrix<In>` | Off-diagonal: a triangle's transposition and empty half decide "stored"; a symmetric class swaps to its upper half. |
| `src/math/ViewReadKernels.hpp:192` | `Src` is `TriangularMatrix<In>` | The first stored column of a packed row is `r` or `r + 1` for a strict triangle. |
| `src/math/ViewReadKernels.hpp:200` | `Src` is `SymmetricMatrix<In>` | The mirrored half applies the class's `mirror` (sign, conjugation); only the symmetric class has one. |
| `src/math/ViewReadKernels.hpp:214` | `Src` is `DiagonalMatrix<In>` | Stored values on the main diagonal, one structural zero elsewhere (`get()` is virtual: float16 trace 11 us, NumPy 4.8). |
| `src/math/ViewReadKernels.hpp:225` | `Src` is `BitScaledMatrix<In>` | A cast view's cells are picked by table from one bit position of each stored row (7.4 us with a select per element). |
| `src/math/ViewReadKernels.hpp:258` | `Src` is `DenseMatrix<bool>` or `TriangularMatrix<bool>` | Bit storage: each bit read from its word (`get()` per bit was about 15 ns). |
| `src/math/ViewReadKernels.hpp:269` | `Src` is `DenseMatrix<bool>` | Dense bit rows have a fixed stride; the bit triangle has per-row offsets and a first column. |
| `src/math/ViewReadKernels.hpp:316` | `Src` is `IdentityMatrix<In>` | One value along the whole diagonal, computed once. |
| `include/pycauset/math/DerivedAlgebra.hpp:311` | `V` is `ReductionValue` | Derived-cache rule for a reduction: scale the cached sum by the view's factor, keep the integer kind only under factor 1. |
| `include/pycauset/math/DerivedAlgebra.hpp:328` | `V` is `std::complex<double>` | The cached value is a determinant: multiplied by `r^n`, mantissa and exponent apart when it would underflow or overflow. |
| `include/pycauset/math/DerivedAlgebra.hpp:345` | `V` is `pair<complex<double>, double>` | The cached value is a slogdet: the phase times `(r / abs(r))^n`, the log plus `n log abs(r)`. |
| `include/pycauset/math/DerivedAlgebra.hpp:352` | `V` is `double` | The cached value is a norm: times `abs(r)`; the remaining arm (rank) returns the value unchanged. |
| `include/pycauset/math/RawRows.hpp:347` | `Src` is `DenseMatrix<bool>` | Raw rows of bit storage: dense bit rows unpack by fixed stride; the bit triangle unpacks from its first stored column. |
| `include/pycauset/math/RawRows.hpp:373` | `Src` is `DenseMatrix<T>` | Dense rows are a `memcpy` per row (windows included), or a column gather when transposed. |
| `include/pycauset/math/RawRows.hpp:385` | `Src` is `DiagonalMatrix<T>` | Zero fill, then the stored diagonal values. |
| `include/pycauset/math/RawRows.hpp:395` | `Src` is `TriangularMatrix<T>` | Packed triangle rows copied behind a zero fill; the other arm is the symmetric family's mirrored rows. |

## Kernel choice: complex (15)

| Location | Condition | What the arms do |
| --- | --- | --- |
| `src/compute/cpu/CpuLinalg.cpp:197` | `is_complex_v<T>` | LAPACK `?geev`: the complex routine returns complex eigenvalues directly; the real one returns `wr` / `wi` and packs conjugate eigenvector pairs in adjacent real columns, which are unpacked. |
| `src/compute/cpu/CpuMatmul.cpp:387` | `T` is complex64 or complex128 | Dense complex product: a conjugated operand becomes BLAS's `ConjNoTrans` / `ConjTrans` op in `?gemm` and contributes conj(its factor); no operand is written out. |
| `src/compute/cpu/CpuMatmul.cpp:740` | `T` is float32 or float64 | `triangular_gemm`: real blocks call `?gemm` plainly; complex blocks pass the operands' conjugation as BLAS conj ops. |
| `src/compute/cpu/CpuMatmul.cpp:838` | `T` is complex64 or complex128 | Complex triangles always take `triangular_gemm` (the row kernel without SIMD ran at 0.6x NumPy) and conjugate factors; real triangles fall back to the row-axpy kernel below n = 128 or above 2 GiB of scratch. |
| `src/compute/cpu/CpuSolverMatvec.cpp:703` | `is_std_complex_v<W>` | Diagonal matvec: a complex diagonal times a complex x is compiled only for the complex128 result; a real diagonal scales x's parts (the complex product added 0 * inf). |
| `src/compute/cpu/CpuSolverMatvec.cpp:825` | `is_std_complex_v<W>` | The view applied to (A_raw x): complex results multiply by the factor or its conjugate; real results by the factor's real part. |
| `src/compute/cpu/CpuSolverMatvec.cpp:870` | `is_std_complex_v<W>` | Packed matvec: only complex element types have Hermitian and skew-Hermitian classes (scatter with conjugation); real types return false for them. |
| `src/compute/cpu/CpuSolverMatvec.cpp:916` | `is_std_complex_v<V>` | The mirror of a scattered value: a complex value's imaginary part times `cs` (-1 for a Hermitian mirror); a real value unchanged. |
| `src/compute/cpu/CpuSolverMatvec.cpp:947` | `is_std_complex_v<W>` | Four-row fused gather / scatter: complex takes `fused4_complex` on split real and imaginary parts; real takes `fused4_real`. |
| `src/compute/cpu/LuFactor.hpp:40` | `lu_detail::is_complex<T>` | The pivot measure of `i?amax`: abs(re) + abs(im) for complex, abs(v) for real (LAPACK's own measure, so pivots match). |
| `src/math/Conversions.cpp:455` | `T` is complex64 or complex128 | A packed complex class under a finite factor or conjugation is copied out dense and the view applied in place (complex128 `H.conj() >= k` at n = 1024: 4.9 ms through the general path, NumPy 1.4); other dtypes copy only when unviewed. |
| `src/math/Decompositions.cpp:314` | `is_floating_point_v<E>` | Back-substitution's division by the pivot: real divides; complex multiplies by the reciprocal formed by the ratio method (a complex division differed from NumPy in the last bit in 2 of 3 cases). |
| `src/math/ElementwiseMath.cpp:188` | `values::is_complex_v<C>` | The math functor calls `complex_fn<F>` (branch cuts, NumPy's complex definitions) for complex; the next arm asks the rulebook for real vs integer. |
| `src/math/ElementwiseMath.cpp:344` | `values::is_complex_v<T>` | `pow_value`: complex powers go through `npy_cpow` (small integer exponents by repeated product, else exp(b log a), as glibc and NumPy); real ones through `std::pow`. |
| `src/math/VectorProducts.cpp:533` | `T` is complex64 or complex128 | Cross product of complex vectors: the plain complex product, rounded per part to half precision when the result dtype is complex_float16; the remaining arm (bool, the half storage types) throws "no kernel". |

## Kernel choice: precision / SIMD lanes (12)

| Location | Condition | What the arms do |
| --- | --- | --- |
| `src/compute/cpu/CpuSolverMatvec.cpp:269` | `R` is float | MSVC lane build of `fused4_complex`: float parts take `AvxF` / `Sse2F` lanes (chosen at run time). |
| `src/compute/cpu/CpuSolverMatvec.cpp:271` | `R` is double | The same kernel on `AvxD` / `Sse2D` lanes; any other type falls to the scalar `fused4_complex`. |
| `src/math/ElementwiseMath.cpp:334` | `P` is float | A complex64 power is computed in complex128 and rounded once (exp(b log a) in single precision loses the bits of b log a); complex128 computes in place. |
| `src/math/LinearAlgebra.cpp:809` | `W` is double | Diagonal x dense: a double operand value is rounded to float32 first when the kernel dtype is float32, as the dense kernel's operands would be. |
| `src/math/LinearAlgebra.cpp:811` | `W` is `complex<double>` | The same rounding to complex64; the remaining arm (int64) returns the value unchanged. |
| `src/math/Reductions.cpp:471` | `T` is float | MSVC lane build of the min / max span: float takes `minmax_lanes::AvxF` / `Sse2F` (MSVC leaves float min / max reductions scalar). |
| `src/math/Reductions.cpp:473` | `T` is double | The same scan on `AvxD` / `Sse2D` lanes; integers fall to the `omp simd` span. |
| `src/math/Reductions.cpp:596` | `Rules<T>::is_float` and `Rules<T>::Wide` is `W` | Picks the result vector dtype whose accumulation type is `W` (double or complex128 sums), rounding each sum once into `T`. |
| `src/math/Reductions.cpp:709` | `R` is double | Sum of squares: double spans through `cblas_ddot` in blocks of 8,192 (one thread, so the result does not depend on the thread count). |
| `src/math/Reductions.cpp:714` | `R` is float | float32 is widened to double in SSE2 lanes (OpenBLAS's `dsdot` adds in single precision: (3e19, 4e19, 0...) gave inf); the remaining arms are exact integer blocks. |
| `src/math/VectorProducts.cpp:372` | `C` is `complex<double>` | Complex dot: complex128 calls `cblas_zdotu` / `zdotc` per block (the plain loop ran at 0.35x NumPy); complex64 accumulates the parts in double in a loop. |
| `src/math/ZipFamily.hpp:303` | `Rules<C>::is_real` and `Out` is `C` | A float / double zip with a same-type result runs the AVX2-compiled copy of the span loop when the CPU has AVX2 (GCC / Clang only; 5-10% at 2^22). |

## Half-precision storage (5)

| Location | Condition | What the arms do |
| --- | --- | --- |
| `src/math/Gather.cpp:408` | `R` is `T` | Row gather: every dtype but the halves is read in its own type and a contiguous column run is a `memcpy`; halves are read wide (`wide_t<T>`) and narrowed per element. |
| `src/math/MapFamily.hpp:101` | `Out` is not `float16_t` or `complex_half` | The structural-zero fill value `f(zero)` is cast straight to `Out`; half results skip this shortcut and go through the bulk narrowing below. |
| `src/math/MapFamily.hpp:139` | `is_floating_point_v<C>` and `Out` is not `float16_t` | A real factor view is applied inside the map loop on storage (`scaled_row`); not for float16 results, which narrow in chunks. The first operand equals `Rules<C>::scaled_reads`. |
| `src/math/MapFamily.hpp:148` | `Out` is `float16_t` or `complex_half` | Half results are computed 512 at a time and narrowed in bulk with F16C (one at a time the conversion was a third of a float16 exp), double results rounded to odd first so the half is rounded once. |
| `src/math/VectorOps.cpp:298` | `T` is `float16_t` or `complex_half` | `diagonal_of`: the wide values are rounded to float then to halves in bulk (`floats_to_halves`); other dtypes cast per element. |

## Integer width / exactness (9)

| Location | Condition | What the arms do |
| --- | --- | --- |
| `src/compute/cpu/CpuMatmul.cpp:1001` | `O` is not `int32_t` | Path-count kernel: an int8 / int16 result needs an int32 row buffer; an int32 result does not. |
| `src/compute/cpu/CpuMatmul.cpp:1006` | `O` is `int32_t` | The int32 accumulator is the result row itself (in place) or the buffer. |
| `src/compute/cpu/CpuMatmul.cpp:1022` | `O` is not `int32_t` | The buffer is narrowed into the int8 / int16 result (a count is at most n - 2, so it fits by the value bounds). |
| `src/math/Conversions.cpp:615` | `T` is not bool, int64 or uint64 | `diagonal_dense` writes diagonal values that passed through a double: only dtypes a double holds exactly; bool and the 64-bit integers take the general conversion. |
| `src/math/ElementwiseMath.cpp:146` | `T` is `uint64_t` | Integer abs: uint64 holds abs(int64) values cast modulo 2^64, so a value with the top bit set is negated; other unsigned types return x, signed ones negate when negative. |
| `src/math/LinearAlgebra.cpp:826` | `W` is `int64_t` | Diagonal x dense, integer results: each product is formed in 128 bits with an overflow check against the result dtype's range (uint64 operands zero-extended); float and complex products go through `from_complex`. |
| `src/math/LinearAlgebra.cpp:1166` | `W` is `int64_t` | Diagonal x triangular: the same 128-bit checked product, raising on overflow. |
| `include/pycauset/core/Int128.hpp:97` | `I` is bool | `int128` to an integer type: bool is "any bit set"; other types take the low 64 bits, as the built-in conversion. |
| `include/pycauset/core/Int128.hpp:180` | `is_signed_v<I>` | `int128` from an integer: a signed source sign-extends into the high word; an unsigned one zero-fills. |

## Could ask the rulebook (2)

Each condition has the same value as the named member for every type the template is
instantiated with. Both rows can be removed; the reason each is still counted is given.

| Location | Condition | What the arms do, and the member that answers |
| --- | --- | --- |
| `src/math/ScalarOpsDetail.hpp:70` | `is_arithmetic_v<R>` | `convert_in`: a real `R` by cast, a complex `R` as (value, 0). `Rules<R>::kind != Kind::Complex` answers it. Left as it is because the function was being changed by other work when the other tests of this kind were moved. |
| `include/pycauset/core/Errors.hpp:52` | `is_arithmetic_v<T>` | `require_finite`: `isfinite` of a real value, or of both parts. `Rules<T>::isfinite(p[i])` does both, but a core header does not include a math header (`DtypeRules.hpp`). |

## Other (6)

| Location | Condition | What the arms do |
| --- | --- | --- |
| `src/compute/cpu/CpuKernelsCommon.hpp:235` | `T` is `U` | Same-type shortcut: an unscaled double operand read as double is a `memcpy` (or a strided copy); other operand types convert per element through double. |
| `src/math/MatVec.cpp:60` | `is_arithmetic_v<T>` or complex64 / complex128 | Outer product under `visit_dtype`: every dtype except the half storage types gets the plain-product loop (bool is excluded by the rulebook test inside); halves throw "no kernel" (the compute dtype is never a half). |
| `src/math/Reductions.cpp:1106` | `T` is not `complex<double>` | Magnitudes of a bit view: `BitScaledMatrix<T>` exists only for real cells, so the cast for it is compiled only for real `T`. |
| `src/math/VectorOps.cpp:275` | `T` is `W` or complex64 | `diagonal_of`: when the diagonal reader's type is the dtype (int64, float64, complex128, complex64) it writes straight into the result; other dtypes read wide into a buffer and narrow. |
| `src/math/VectorProducts.cpp:516` | `is_arithmetic_v<T>` and not bool | Cross product under `visit_dtype`: integers and real floats take the wrapping / real formula (float16 results rounded per product); the next arm is complex; bool and the half storage types throw. |
| `include/pycauset/math/DerivedAlgebra.hpp:106` | `T` is not `complex<double>` | `pattern_unit_as`: cast views (`BitScaledMatrix<T>`) are real, so the cast for them is compiled only for real `T`. |

`MatVec.cpp:60` together with its inner `!Rules<T>::is_bool` equals `values::is_compute_v<T>`
(Values.hpp), and `VectorProducts.cpp:516` equals `values::is_compute_v<T>` with a non-complex
kind. That trait belongs to the value reader, not to `rules::Rules<T>`, so the rows are not
listed under "Could ask the rulebook".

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
