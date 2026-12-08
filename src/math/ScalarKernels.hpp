// Internal to src/math: the scalar-op kernels (a op s for every source class into a result
// element type R). ScalarOps.cpp holds the entry points and rules; the kernels are compiled in
// ScalarKernels*.cpp (two integer result types per file, one float or complex type per file): one translation unit instantiating all twelve
// took more than 13 GB and ~10 minutes to compile, so builds ran one compile at a time (session
// 11, build-time work).
#pragma once

#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "ScalarOpsDetail.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/math/Bitwise.hpp"
#include "pycauset/math/RawRows.hpp"
#include "pycauset/math/ValueBounds.hpp"
#include "pycauset/math/Reductions.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <atomic>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/DiagonalMatrix.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/matrix/SymmetricMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/math/ViewValue.hpp"
#include "pycauset/math/VectorOps.hpp"
#include "pycauset/vector/VectorBase.hpp"
#include <cstring>
#include <utility>
#include "pycauset/core/Int128.hpp"

namespace pycauset {

namespace {

template <typename T>
struct dtype_of;
#define PYCAUSET_DTYPE_OF(T, D) template <> struct dtype_of<T> { static constexpr DataType value = D; };
PYCAUSET_DTYPE_OF(int8_t, DataType::INT8)
PYCAUSET_DTYPE_OF(int16_t, DataType::INT16)
PYCAUSET_DTYPE_OF(int32_t, DataType::INT32)
PYCAUSET_DTYPE_OF(int64_t, DataType::INT64)
PYCAUSET_DTYPE_OF(uint8_t, DataType::UINT8)
PYCAUSET_DTYPE_OF(uint16_t, DataType::UINT16)
PYCAUSET_DTYPE_OF(uint32_t, DataType::UINT32)
PYCAUSET_DTYPE_OF(uint64_t, DataType::UINT64)
PYCAUSET_DTYPE_OF(float, DataType::FLOAT32)
PYCAUSET_DTYPE_OF(double, DataType::FLOAT64)
PYCAUSET_DTYPE_OF(std::complex<float>, DataType::COMPLEX_FLOAT32)
PYCAUSET_DTYPE_OF(std::complex<double>, DataType::COMPLEX_FLOAT64)
#undef PYCAUSET_DTYPE_OF

// Does `x op s` map 0 to 0 (so a triangular input stays triangular)?
inline bool preserves_zero(ScalarOpKind op, const ScalarArg& s) {
    const std::complex<double> c = s.as_complex();
    const bool finite = std::isfinite(c.real()) && std::isfinite(c.imag());
    switch (op) {
        case ScalarOpKind::Mul: return finite;
        case ScalarOpKind::TrueDiv: return finite && c != std::complex<double>(0.0, 0.0);
        case ScalarOpKind::Add:
        case ScalarOpKind::Sub:
        case ScalarOpKind::RSub: return c == std::complex<double>(0.0, 0.0);
        case ScalarOpKind::RTrueDiv: return false;
    }
    return false;
}

// Does `A op s` keep A's class (its structural zeros stay 0)? A structural zero times anything is
// 0 (R1.md §8; ViewValue.hpp's structural_zero), so a product always does, inf and nan factors
// included: int32 T * inf and causal C * inf were dense, the float64 views T * inf triangular
// (VERIFY 198). Other operations: where 0 op s is 0.
inline bool keeps_structural_zeros(ScalarOpKind op, const ScalarArg& s) {
    return op == ScalarOpKind::Mul || preserves_zero(op, s);
}

// Scalar converted to the result element type R (range already checked for ints).
template <typename R>
R scalar_as(const ScalarArg& s) {
    if constexpr (std::is_integral_v<R>) {
        return s.negative ? static_cast<R>(s.i) : static_cast<R>(s.u);
    } else if constexpr (std::is_floating_point_v<R>) {
        return static_cast<R>(s.as_complex().real());
    } else {
        using V = typename R::value_type;
        const auto c = s.as_complex();
        return R(static_cast<V>(c.real()), static_cast<V>(c.imag()));
    }
}

// Forced inline: in apply_span the operator is a compile-time constant, and inlined the
// switch folds away; out of line it was a call per element (v * 2j for int16: 80% of the time).
#if defined(__GNUC__) || defined(__clang__)
#define PYCAUSET_FORCE_INLINE inline __attribute__((always_inline))
#elif defined(_MSC_VER)
#define PYCAUSET_FORCE_INLINE __forceinline
#else
#define PYCAUSET_FORCE_INLINE inline
#endif

template <typename R>
PYCAUSET_FORCE_INLINE R apply(ScalarOpKind op, R x, R s) {
    if constexpr (std::is_integral_v<R>) {
        switch (op) {
            case ScalarOpKind::Add: return static_cast<R>(scalar::WrapPlus{}(x, s));
            case ScalarOpKind::Sub: return static_cast<R>(scalar::WrapMinus{}(x, s));
            case ScalarOpKind::RSub: return static_cast<R>(scalar::WrapMinus{}(s, x));
            case ScalarOpKind::Mul: return static_cast<R>(scalar::WrapMultiplies{}(x, s));
            default: throw std::logic_error("integer result for true division");
        }
    } else {
        switch (op) {
            case ScalarOpKind::Add: return x + s;
            case ScalarOpKind::Sub: return x - s;
            case ScalarOpKind::RSub: return s - x;
            // x * 1 is x. Not computed: complex (inf + 0j) * (1 + 0j) is inf + nan j, and
            // convert / dtype conversions are "multiply by 1".
            case ScalarOpKind::Mul: return s == R(1) ? x : scalar::multiply(x, s);
            case ScalarOpKind::TrueDiv: return scalar::true_divide(x, s);
            case ScalarOpKind::RTrueDiv: return scalar::true_divide(s, x);
        }
    }
    return x;
}

// Convert an input element to the result type R.
template <typename R, typename In>
R convert_in(In v) {
    if constexpr (std::is_same_v<In, bool>) {
        return static_cast<R>(v ? 1 : 0);
    } else if constexpr (std::is_integral_v<R> || std::is_floating_point_v<R>) {
        // A float into uint8 / uint16 through int32, as NumPy on x86 (from_logical's rule).
        if constexpr (std::is_unsigned_v<R> && sizeof(R) < 4 && std::is_floating_point_v<In>)
            return static_cast<R>(static_cast<int32_t>(v));
        return static_cast<R>(v);
    } else if constexpr (std::is_same_v<In, std::complex<float>> || std::is_same_v<In, std::complex<double>>) {
        return static_cast<R>(v);  // complex to complex
    } else if constexpr (std::is_same_v<In, complex_half>) {
        return static_cast<R>(static_cast<std::complex<double>>(v));  // exact widening, then R
    } else {
        using V = typename R::value_type;
        return R(static_cast<V>(v), V(0));
    }
}

// Calls f(flat index, i, j) for every element of a rows x cols row-major result, in parallel
// over fixed blocks of the flat range (so a 1 x n vector-shaped result is parallel too).
template <typename F>
void for_each_block(uint64_t rows, uint64_t cols, F&& f) {
    const uint64_t total = rows * cols;
    if (total == 0) return;
    constexpr uint64_t kBlock = 1u << 14;
    ParallelFor(0, (total + kBlock - 1) / kBlock, [&](size_t b) {
        uint64_t idx = static_cast<uint64_t>(b) * kBlock;
        const uint64_t end = std::min(total, idx + kBlock);
        uint64_t i = idx / cols, j = idx % cols;
        for (; idx < end; ++idx) {
            f(idx, i, j);
            if (++j == cols) { j = 0; ++i; }
        }
    });
}

// The same blocks without the (i, j) bookkeeping: f(begin, end) runs a plain loop the
// compiler can vectorize (the per-element row / column branch above prevented that).
template <typename F>
void for_each_span(uint64_t total, F&& f) {
    if (total == 0) return;
    constexpr uint64_t kBlock = 1u << 14;
    ParallelFor(0, (total + kBlock - 1) / kBlock, [&](size_t b) {
        const uint64_t begin = static_cast<uint64_t>(b) * kBlock;
        f(begin, std::min(total, begin + kBlock));
    });
}

// Integer factor of an integer view (1 for plain matrices and for non-integer dtypes).
inline int64_t int_view_factor(const MatrixBase& a) {
    if (is_int_dtype(a.get_data_type()) && scalar::is_exact_int_factor(a.get_scalar())) {
        return static_cast<int64_t>(a.get_scalar().real());
    }
    return 1;
}

template <typename Src>
inline constexpr bool is_symmetric_src_v = false;
template <typename T>
inline constexpr bool is_symmetric_src_v<SymmetricMatrix<T>> = true;
template <typename Src>
inline constexpr bool is_diagonal_src_v = false;
template <typename T>
inline constexpr bool is_diagonal_src_v<DiagonalMatrix<T>> = true;
template <typename T>
inline constexpr bool is_diagonal_src_v<IdentityMatrix<T>> = true;  // read as the diagonal it is

// Typed source: reads element (i, j) of a concrete input class exactly.
template <typename In>
inline constexpr bool is_std_complex_v = std::is_same_v<In, std::complex<float>> || std::is_same_v<In, std::complex<double>>;

// The view (factor, conjugation) of complex storage applied in place over a span (ViewValue.hpp's
// view_values: the factor's case decided once). The value is rounded to In once, as the wide
// reader's is when it is narrowed to the same type.
template <typename In>
inline void complex_view_span(In* p, uint64_t len, std::complex<double> s, bool conj) {
    view_values(p, 1, len, s, conj, p);
}

template <typename In, typename Src>
struct TypedReader {
    const Src& m;
    int64_t k = 1;     // integer view factor, applied with NumPy's wrapping
    double f = 1.0;    // real float view factor (O(1) views of float32/float64 inputs)
    // Complex storage: the view (run_for_result passes one only for symmetric-family storage
    // into the same complex type, finite factors).
    std::complex<double> cf{1.0, 0.0};
    bool cj = false;
    // A Hermitian / skew-Hermitian source: its diagonal under the view is hermitian_diagonal's
    // (real, imaginary), as every reader gives it: `2 * H + 0` with inf on the diagonal was
    // inf + nan i, where the export is inf + 0i (VERIFY 110).
    int herm = 0;  // 0 none, 1 Hermitian, 2 skew-Hermitian
    In operator()(uint64_t i, uint64_t j) const {
        if constexpr (is_std_complex_v<In>) {
            if (herm != 0 && i == j && complex_view())
                return static_cast<In>(hermitian_diagonal(view_value(m.get(i, j), cf, cj), cf, herm == 2));
        }
        return scale(m.get(i, j));
    }
    bool complex_view() const { return is_std_complex_v<In> && (cj || cf != std::complex<double>(1.0, 0.0)); }
    // A stored value through the factor (the logical value of an untransposed stored element).
    In scale(In v) const {
        if constexpr (std::is_integral_v<In> && !std::is_same_v<In, bool>) {
            return k == 1 ? v : scalar::wrap_scale(v, k);
        } else if constexpr (std::is_floating_point_v<In>) {
            // Same rounding as the virtual accessor: stored value times the factor in double.
            return f == 1.0 ? v : static_cast<In>(static_cast<double>(v) * f);
        } else if constexpr (is_std_complex_v<In>) {
            return complex_view() ? static_cast<In>(view_value(v, cf, cj)) : v;
        } else {
            return v;
        }
    }
    // Rows of raw values (RawRows.hpp) through the complex view; an antisymmetric diagonal stays
    // +0 whatever the view (the class's rule, as the wide reader writes it).
    void view_rows(In* raw, uint64_t r0, uint64_t r1, uint64_t cols, bool anti) const {
        if constexpr (is_std_complex_v<In>) {
            if (!complex_view()) return;
            // (The stored diagonal before the view, for the Hermitian rule.)
            std::vector<In> d;
            if (herm != 0)
                for (uint64_t i = r0; i < r1 && i < cols; ++i) d.push_back(raw[(i - r0) * cols + i]);
            complex_view_span(raw, (r1 - r0) * cols, cf, cj);
            if (anti)
                for (uint64_t i = r0; i < r1 && i < cols; ++i) raw[(i - r0) * cols + i] = In(0);
            if (herm != 0)
                for (uint64_t i = r0; i < r1 && i < cols; ++i)
                    raw[(i - r0) * cols + i] = static_cast<In>(hermitian_diagonal(view_value(d[i - r0], cf, cj), cf, herm == 2));
        }
    }
};

// A real source times a complex scalar (A * 1j of a float matrix): NumPy's product of (x + 0j)
// and s, its two zero products hoisted (the same bits as scalar::multiply, nan and signed zeros
// included), so the loop has no complex multiply or branch per element: float32 A * 1.5j at
// n = 1024 1.9 ms, NumPy 0.78. A function template, not code in apply_span's
// generic lambda: R::value_type there is checked for every R (clang and MSVC; CLAUDE.md).
template <typename R, typename In, bool Scaled>
void complex_times_real_span(const In* __restrict x, R* __restrict z, uint64_t n, R s, int64_t k, double f) {
    using V = typename R::value_type;
    const V sr = s.real(), si = s.imag();
    const V c0 = V(0) * si, c1 = V(0) * sr;
    for (uint64_t q = 0; q < n; ++q) {
        In v = x[q];
        if constexpr (Scaled) {
            if constexpr (std::is_same_v<In, bool>) {
            } else if constexpr (std::is_integral_v<In>) v = scalar::wrap_scale(v, k);
            else if constexpr (std::is_floating_point_v<In>) v = static_cast<In>(static_cast<double>(v) * f);
        }
        const V xr = convert_in<R>(v).real();
        z[q] = R(xr * sr - c0, xr * si + c1);
    }
}

// out[q] = apply(op, src[q] scaled by the integer factor k / real factor f, s) for q < len,
// with op, and whether there is a factor, fixed at compile time: a switch per element kept the
// loop scalar. Locals and restrict: int8 / uint8 are char types, which may alias anything, so
// through captures every store could change the operands (int8 + 7 was 0.1x NumPy).
template <typename R, typename In>
void apply_span(ScalarOpKind op, const In* __restrict src, R* __restrict out, uint64_t len, R sv, int64_t k,
                double f) {
    if constexpr (std::is_same_v<In, bool>) {
        // A bit source has two results, op(0) and op(1): computed once by the loop below, then
        // picked per element by masks (select_by_bytes). The loop's bit-to-value product became
        // a branch per element on random bits (bool B * 2.5 at n = 1024 1.25 ms, NumPy 0.65).
        if (len > 2) {
            static constexpr bool kTwo[2] = {false, true};
            R two[2];
            apply_span<R, bool>(op, kTwo, two, 2, sv, k, f);
            select_by_bytes(src, len, two[0], two[1], out);
            return;
        }
    }
    bool scaled = false;  // bit sources are only read with factor 1 (run_for_result's `plain`)
    if constexpr (std::is_integral_v<In> && !std::is_same_v<In, bool>) scaled = k != 1;
    else if constexpr (std::is_floating_point_v<In>) scaled = f != 1.0;
    auto loop = [&](auto op_c, auto scaled_c) {
        constexpr ScalarOpKind O = decltype(op_c)::value;
        const In* __restrict x = src;
        R* __restrict z = out;
        const R s_local = sv;
        const int64_t k_local = k;
        const double f_local = f;
        // The bound a local too: captured by reference, an int8 / uint8 / bool store may alias it,
        // so it was reloaded every iteration and the loop did not vectorize (int8 S + 3 at 1.4 ns
        // an element; ParallelUtils.hpp's note on char-typed stores).
        const uint64_t n_local = len;
        // A real source times a complex scalar: complex_times_real_span (above).
        if constexpr (O == ScalarOpKind::Mul && (std::is_same_v<R, std::complex<float>> || std::is_same_v<R, std::complex<double>>) &&
                      (std::is_arithmetic_v<In> || std::is_same_v<In, pycauset::float16_t>)) {
            if (!(s_local == R(1))) {
                complex_times_real_span<R, In, decltype(scaled_c)::value>(x, z, n_local, s_local, k_local, f_local);
                return;
            }
        }
        for (uint64_t q = 0; q < n_local; ++q) {
            In v = x[q];
            if constexpr (decltype(scaled_c)::value) {
                if constexpr (std::is_same_v<In, bool>) {
                } else if constexpr (std::is_integral_v<In>) v = scalar::wrap_scale(v, k_local);
                else if constexpr (std::is_floating_point_v<In>) v = static_cast<In>(static_cast<double>(v) * f_local);
            }
            z[q] = apply<R>(O, convert_in<R>(v), s_local);
        }
        (void)k_local;
        (void)f_local;
    };
    auto with_op = [&](auto scaled_c) {
        switch (op) {
            case ScalarOpKind::Add: loop(std::integral_constant<ScalarOpKind, ScalarOpKind::Add>{}, scaled_c); break;
            case ScalarOpKind::Sub: loop(std::integral_constant<ScalarOpKind, ScalarOpKind::Sub>{}, scaled_c); break;
            case ScalarOpKind::RSub: loop(std::integral_constant<ScalarOpKind, ScalarOpKind::RSub>{}, scaled_c); break;
            case ScalarOpKind::Mul: loop(std::integral_constant<ScalarOpKind, ScalarOpKind::Mul>{}, scaled_c); break;
            case ScalarOpKind::TrueDiv: loop(std::integral_constant<ScalarOpKind, ScalarOpKind::TrueDiv>{}, scaled_c); break;
            case ScalarOpKind::RTrueDiv: loop(std::integral_constant<ScalarOpKind, ScalarOpKind::RTrueDiv>{}, scaled_c); break;
        }
    };
    if (scaled) with_op(std::true_type{});
    else with_op(std::false_type{});
}

template <typename R, typename In, typename Src>
std::unique_ptr<MatrixBase> run(const Src& src, const MatrixBase& a, ScalarOpKind op, const ScalarArg& s,
                                bool triangular_in, bool has_diag, bool keep_structure) {
    const uint64_t rows = a.rows(), cols = a.cols();
    const R sv = scalar_as<R>(s);
    TypedReader<In, Src> read{src, int_view_factor(a), is_real_float_dtype(a.get_data_type()) ? a.get_scalar().real() : 1.0};
    if constexpr (is_std_complex_v<In>) {
        read.cf = a.get_scalar();
        read.cj = a.is_conjugated();
        read.herm = a.get_structure() == Structure::HERMITIAN ? 1 : a.get_structure() == Structure::SKEW_HERMITIAN ? 2 : 0;
    }
    [[maybe_unused]] const bool anti_src = a.get_structure() == Structure::ANTISYMMETRIC;

    // Triangular results for every element type (each has a Python class since the structure
    // classes; complex: they became dense, e.g. 1j * C).
    constexpr bool tri_capable = true;
    if constexpr (tri_capable) if (keep_structure && triangular_in && keeps_structural_zeros(op, s)) {
        auto out = std::make_unique<TriangularMatrix<R>>(rows, std::string(), has_diag);
        const bool lower = a.is_transposed();
        out->set_transposed(lower);
        // The result stores the same triangle as the input (a transposed input gives a
        // transposed result): stored row i in, stored row i out, through the typed span loop.
        // Element by element through get / set it was 80 ns per element (a 2000 x 2000 causal
        // matrix cast to int32 took 165 ms, 9x the product it fed).
        if constexpr (std::is_same_v<Src, TriangularMatrix<In>> && !std::is_same_v<R, bool>) if (!a.is_subview()) {
            const uint64_t n = src.base_rows();
            const int64_t k = int_view_factor(a);
            const double f = is_real_float_dtype(a.get_data_type()) ? a.get_scalar().real() : 1.0;
            const char* in_base = static_cast<const char*>(src.require_mapper()->get_data());
            char* out_base = static_cast<char*>(out->require_mapper()->get_data());
            ParallelFor(0, n, [&](size_t i) {
                const uint64_t c0 = has_diag ? i : i + 1;
                if (c0 >= n) return;
                const uint64_t len = n - c0;
                R* orow = reinterpret_cast<R*>(out_base + out->get_row_offset(i));
                if constexpr (std::is_same_v<In, bool>) {
                    const uint64_t* w = reinterpret_cast<const uint64_t*>(in_base + src.get_row_offset(i));
                    std::vector<uint8_t> bits(len);
                    for (uint64_t t = 0; t < len; ++t) bits[t] = static_cast<uint8_t>((w[t / 64] >> (t % 64)) & 1u);
                    apply_span<R, bool>(op, reinterpret_cast<const bool*>(bits.data()), orow, len, sv, k, f);
                } else {
                    apply_span<R, In>(op, reinterpret_cast<const In*>(in_base + src.get_row_offset(i)), orow, len, sv, k, f);
                }
            });
            return out;
        }
        // A cast view over causal bits (k * C, C + cI: BitScaledMatrix), upper: its bulk reader's
        // rows (the view's own values, before the factor), a block at a time, then the same span
        // loop. Through get / set per element (C * 2.5) * 1j took 37 ms at n = 1024, NumPy's
        // complex product 1.5.
        if constexpr (is_bit_scaled_v<Src> && !std::is_same_v<R, bool>) if (!a.is_subview() && !lower) {
            const uint64_t n = rows;
            const int64_t k = int_view_factor(a);
            const double f = is_real_float_dtype(a.get_data_type()) ? a.get_scalar().real() : 1.0;
            char* out_base = static_cast<char*>(out->require_mapper()->get_data());
            const uint64_t tl = std::clamp<uint64_t>(std::min<uint64_t>(n / 32, 8192 / std::max<uint64_t>(n, 1)), 1, 64);
            std::atomic<bool> ok{true};
            ParallelFor(0, (n + tl - 1) / tl, [&](size_t t) {
                const uint64_t r0 = t * tl, r1 = std::min(n, r0 + tl);
                std::vector<In> buf((r1 - r0) * n);
                if (!raw_rows<In>(src, r0, r1, buf.data())) {
                    ok = false;
                    return;
                }
                for (uint64_t i = r0; i < r1; ++i) {
                    const uint64_t c0 = has_diag ? i : i + 1;
                    if (c0 >= n) continue;
                    apply_span<R, In>(op, buf.data() + (i - r0) * n + c0, reinterpret_cast<R*>(out_base + out->get_row_offset(i)),
                                      n - c0, sv, k, f);
                }
            });
            if (ok) return out;
        }
        ParallelFor(0, rows, [&](size_t i) {
            const uint64_t j0 = lower ? 0 : (has_diag ? i : i + 1);
            const uint64_t j1 = lower ? (has_diag ? i + 1 : i) : cols;
            for (uint64_t j = j0; j < j1; ++j) {
                out->set(i, j, apply<R>(op, convert_in<R>(read(i, j)), sv));
            }
        });
        return out;
    }

    // Diagonal input: a zero-preserving op (k * D, -D, D / k) keeps the diagonal, as the lazy
    // integer view does; it went dense (the eager class must be the lazy one, LAZY.md section 2;
    // found by the lazy / eager class sweep). Square sources only: a DiagonalMatrix is n x n, and
    // a rectangular identity came out as a square diagonal of order `rows` (the wrong shape); it
    // takes the dense path below.
    if constexpr (is_diagonal_src_v<Src>) if (keep_structure && keeps_structural_zeros(op, s) && rows == cols) {
        auto out = std::make_unique<DiagonalMatrix<R>>(rows, std::string());
        const uint64_t n = std::min(rows, cols);
        for (uint64_t i = 0; i < n; ++i) out->set_diagonal(i, apply<R>(op, convert_in<R>(read(i, i)), sv));
        return out;
    }

    // Symmetric input: every scalar op keeps A == A^T; only zero-preserving ones keep
    // A == -A^T. Keeping the structure here makes the eager result the same class as the
    // lazy view (LAZY.md section 2; found by the PYCAUSET_LAZY=0 oracle run).
    // (A complex result keeps the structure only from a real source: a scalar multiple of a real
    // symmetric / antisymmetric matrix is complex symmetric / antisymmetric, 1j * (C - C.T) included;
    // a complex Hermitian source times a complex factor is not Hermitian.)
    // A complex symmetric or antisymmetric source keeps its kind under any scalar too (k A^T = (k A)^T);
    // only the Hermitian kinds do not (complex antisymmetric / 3 went dense, while
    // the lazy closure i (C - C^T) / 3 stays antisymmetric).
    constexpr bool real_case = !(std::is_same_v<R, std::complex<float>> || std::is_same_v<R, std::complex<double>>) ||
                               !(std::is_same_v<In, std::complex<float>> || std::is_same_v<In, std::complex<double>> ||
                                 std::is_same_v<In, complex_half>);
    // A plain Hermitian / skew-Hermitian source under a finite real scalar: the same kind (x * s,
    // x / s of every stored value; + and - keep a Hermitian's diagonal real too). A complex
    // factor would not (H * 1j is skew-Hermitian, H * (1 + 1j) has no structure), nor an
    // infinite one (24b: the diagonal's structural part stays 0, which the stored op does not
    // give). H / 3 was dense (VERIFY 234).
    if constexpr (is_symmetric_src_v<Src> && std::is_same_v<R, In> &&
                  (std::is_same_v<R, std::complex<float>> || std::is_same_v<R, std::complex<double>>)) {
        const Structure hk = a.get_structure();
        const std::complex<double> k = s.as_complex();
        const bool herm = hk == Structure::HERMITIAN, skew = hk == Structure::SKEW_HERMITIAN;
        const bool real_finite = k.imag() == 0.0 && std::isfinite(k.real());
        const bool op_kind = op == ScalarOpKind::Mul || (op == ScalarOpKind::TrueDiv && k.real() != 0.0) ||
                             (herm && (op == ScalarOpKind::Add || op == ScalarOpKind::Sub || op == ScalarOpKind::RSub));
        const bool plain_src = !a.is_subview() && a.get_scalar() == std::complex<double>(1.0, 0.0) && !a.is_conjugated() &&
                               !a.is_transposed();
        if (keep_structure && (herm || skew) && real_finite && op_kind && plain_src) {
            std::unique_ptr<SymmetricMatrix<R>> out;
            {
                UninitializedStorage u;  // every byte is written below
                out = std::make_unique<SymmetricMatrix<R>>(rows, std::string(), hk);
            }
            const size_t bytes = out->require_mapper()->get_data_size();
            if (src.require_mapper()->get_data_size() == bytes) {
                const In* x = src.data();
                R* z = out->data();
                ParallelForRange(0, bytes / sizeof(R), [&](size_t k0, size_t k1) {
                    apply_span<R, In>(op, x + k0, z + k0, k1 - k0, sv, 1, 1.0);
                });
                // The diagonal's structural part stays 0 (24b): complex arithmetic on -inf + 0i
                // gives -inf + nan i (x / 2, x * 2: NumPy's too), which the element read
                // corrected and the export, rows and sum did not (H / 2: V[1, 1] -inf + 0i, its
                // export -inf + nan i; round 20, VERIFY 264). Only a nan made there is replaced.
                char* base = reinterpret_cast<char*>(z);
                for (uint64_t i = 0; i < rows; ++i) {
                    R& d = *reinterpret_cast<R*>(base + out->get_row_offset(i));
                    if (herm && std::isnan(d.imag())) d = R(d.real(), 0);
                    if (skew && std::isnan(d.real())) d = R(0, d.imag());
                }
                return out;
            }
        }
    }
    if constexpr (is_symmetric_src_v<Src>) if (keep_structure && (real_case || a.get_structure() == Structure::SYMMETRIC ||
                                                                  a.get_structure() == Structure::ANTISYMMETRIC)) {
        const bool anti = a.get_structure() == Structure::ANTISYMMETRIC;
        if (!anti || keeps_structural_zeros(op, s)) {
            // Same element type and no view (a transposed antisymmetric matrix is negated):
            // the op over the packed storage, one element each (it went through get / set). It
            // writes every byte (row padding included), so the result is not zeroed first (a
            // reused 2 MB block's memset was ~40% of float32 S + 3 at n = 1024).
            bool flat = false;
            if constexpr (std::is_same_v<R, In> && !std::is_same_v<In, bool>)
                flat = !a.is_subview() && a.get_scalar() == std::complex<double>(1.0, 0.0) && !a.is_conjugated() &&
                       !(anti && a.is_transposed());
            std::unique_ptr<SymmetricMatrix<R>> out;
            {
                std::optional<UninitializedStorage> u;
                if (flat) u.emplace();
                out = std::make_unique<SymmetricMatrix<R>>(rows, std::string(), anti ? Structure::ANTISYMMETRIC : Structure::SYMMETRIC);
            }
            if constexpr (std::is_same_v<R, In> && !std::is_same_v<In, bool>) {
                const size_t bytes = out->require_mapper()->get_data_size();
                if (flat && src.require_mapper()->get_data_size() == bytes) {
                    const In* x = src.data();
                    R* z = out->data();
                    // (apply_span: the op dispatched outside the loop, which vectorizes; the switch
                    // per element did not: int8 S + 3 at 1.4 ns an element on one thread.)
                    // Below 1 MB on one thread: the pool's wake-up cost more than the work (int8
                    // S + 3 at n = 1024: 51 us on one thread, 99 on four).
                    if (bytes < (size_t{1} << 20)) {
                        apply_span<R, In>(op, x, z, bytes / sizeof(R), sv, 1, 1.0);
                    } else {
                        ParallelForRange(0, bytes / sizeof(R), [&](size_t k0, size_t k1) {
                            apply_span<R, In>(op, x + k0, z + k0, k1 - k0, sv, 1, 1.0);
                        });
                    }
                    return out;
                }
            }
            // A widening (real to float64 / complex128: 1j * (K - K.T), the Pauli-Jordan operator):
            // the stored rows in parallel, each converted and mapped (serial get / set: 39 ms for an
            // n = 2000 antisymmetric float64, NumPy's 1j * A 26). An antisymmetric
            // result keeps a +0 diagonal.
            // (Integer storage into a wider integer result too: the value-bounds dtype, exact in
            // it; uint8 S - 3 into int16 read each element through the view, 0.64 ms at n = 1024.)
            if constexpr (!std::is_same_v<R, In> && !std::is_same_v<In, bool> &&
                          (std::is_same_v<R, double> || std::is_same_v<R, std::complex<double>> ||
                           (std::is_integral_v<R> && std::is_integral_v<In> && sizeof(R) > sizeof(In)))) {
                if (!a.is_subview() && a.get_scalar() == std::complex<double>(1.0, 0.0) && !a.is_conjugated() &&
                    !(anti && a.is_transposed())) {
                    const auto* in_base = static_cast<const char*>(src.require_mapper()->get_data());
                    auto* out_base = static_cast<char*>(out->require_mapper()->get_data());
                    const R s_local = sv;
                    ParallelFor(0, rows, [&](size_t i) {
                        const In* __restrict xr = reinterpret_cast<const In*>(in_base + src.get_row_offset(i));
                        R* __restrict zr = reinterpret_cast<R*>(out_base + out->get_row_offset(i));
                        const uint64_t len = cols - i;
                        apply_span<R, In>(op, xr, zr, len, s_local, 1, 1.0);
                        if (anti) zr[0] = R(0);
                    });
                    return out;
                }
            }
            // Any other view (a factor, a transposed antisymmetric one, a widening): the same
            // reads, rows in parallel, written straight into the packed rows (one thread through
            // set(): 7 ms for a 1024 x 1024 float64 symmetric with a factor, NumPy 0.5).
            // The antisymmetric diagonal stays the +0 of the new storage.
            {
                auto* out_base = static_cast<char*>(out->require_mapper()->get_data());
                const auto* in_base = static_cast<const char*>(src.require_mapper()->get_data());
                // The stored upper rows through apply_span, which applies the integer or real
                // factor as read.scale does (an op switch per element did not vectorize: int8
                // -K.T at n = 1024 0.24 ms, -K 0.05); complex storage under a view through
                // view_values a span at a time (read.scale's rule), then the same span loop.
                ParallelFor(0, rows, [&](size_t i) {
                    R* zr = reinterpret_cast<R*>(out_base + out->get_row_offset(i));  // zr[j - i] is (i, j)
                    const In* xr = reinterpret_cast<const In*>(in_base + src.get_row_offset(i));
                    const uint64_t j0 = anti ? i + 1 : i;
                    if (j0 >= cols) return;
                    if constexpr (is_std_complex_v<In>) {
                        if (read.complex_view()) {
                            In buf[1024];
                            for (uint64_t j = j0; j < cols; j += 1024) {
                                const uint64_t len = std::min<uint64_t>(1024, cols - j);
                                view_values(xr + (j - i), 1, len, read.cf, read.cj, buf);
                                apply_span<R, In>(op, buf, zr + (j - i), len, sv, 1, 1.0);
                            }
                            return;
                        }
                    }
                    apply_span<R, In>(op, xr + (j0 - i), zr + (j0 - i), cols - j0, sv, read.k, read.f);
                });
            }
            return out;
        }
    }

    std::unique_ptr<DenseMatrix<R>> out;
    {
        // Every element is written below; skip zeroing the storage (not for bit rows: padding).
        std::optional<UninitializedStorage> u;
        if constexpr (!std::is_same_v<R, bool>) u.emplace();
        out = std::make_unique<DenseMatrix<R>>(rows, cols, std::string());
    }
    R* dst = out->data();

    // Diagonal-class source, dense result (I + 3, k - D): every cell off the diagonal is the op of
    // the same logical zero (read once, through the same reader), the diagonal n values. The
    // general loop below read every element: I + 3 of int8 at n = 1024 1 ms, NumPy 0.05.
    if constexpr (is_diagonal_src_v<Src> && !std::is_same_v<R, bool>) {
        if (rows * cols > 1) {
            const R z = apply<R>(op, convert_in<R>(cols > 1 ? read(0, 1) : read(1, 0)), sv);
            for_each_span(rows * cols, [&](uint64_t b, uint64_t e) { std::fill(dst + b, dst + e, z); });
            const uint64_t n = std::min(rows, cols);
            for (uint64_t i = 0; i < n; ++i) dst[i * cols + i] = apply<R>(op, convert_in<R>(read(i, i)), sv);
            return out;
        }
    }

    // Contiguous source, same result dtype (the common case: v + 1, 3 * v, -v): raw pointer,
    // op fixed at compile time. Same arithmetic as the general loop below. Limited to R == In
    // (plus the two common promotions) to keep the instantiation count (and compile memory) small.
    // Also for the two common promotions (to float64 and to complex128: int -> float, real ->
    // complex), which used the per-element general loop (3x NumPy's time for v * 2j), and
    // float32 -> complex64 (float32 A * 1.5j: 2.45 ms at n = 1024, NumPy 0.67).
    constexpr bool fast_pair = std::is_same_v<R, In> || std::is_same_v<R, double> || std::is_same_v<R, std::complex<double>> ||
                               (std::is_same_v<R, std::complex<float>> && std::is_same_v<In, float>);
    if constexpr (std::is_same_v<Src, DenseMatrix<In>> && fast_pair && !std::is_same_v<In, bool>) {
        if (!a.is_transposed() && !a.is_subview() && cols == a.base_cols()) {
            const In* p = src.data();
            for_each_span(rows * cols, [&](uint64_t begin, uint64_t end) {
                apply_span<R, In>(op, p + begin, dst + begin, end - begin, sv, read.k, read.f);
            });
            return out;
        }
    }

    // A transposed dense or triangular source (no window), dense result: computed in the storage's
    // orientation and returned viewed transposed (A^T op k = (A op k)^T). The row tiles gathered
    // the transpose element by element: int8 3 - A.T at n = 1024 0.3 ms, T.T + 3 0.38 ms, NumPy.
    // A triangle's empty part is the op of the logical zero (read once).
    if constexpr ((std::is_same_v<Src, DenseMatrix<In>> || std::is_same_v<Src, TriangularMatrix<In>>) && fast_pair &&
                  !std::is_same_v<In, bool>) {
        constexpr bool kTri = std::is_same_v<Src, TriangularMatrix<In>>;
        // Not for a conversion (convert multiplies by the integer 1: it materializes, and its
        // callers need the logical orientation stored: svd of a transposed view recursed on the
        // transposed result). A real `* 1` never gets here (an O(1) view before the kernels).
        const bool conversion = op == ScalarOpKind::Mul && s.kind == ScalarArg::Kind::Int && !s.negative && s.u == 1;
        if (!conversion && a.is_transposed() && !a.is_subview() && rows * cols > 1 && (!kTri || rows == cols)) {
            const uint64_t sr = cols, sc = rows;  // the storage's shape
            std::unique_ptr<DenseMatrix<R>> t;
            {
                UninitializedStorage u;  // every element is written below
                t = std::make_unique<DenseMatrix<R>>(sr, sc, std::string());
            }
            R* td = t->data();
            bool done = false;
            if constexpr (!kTri) {
                if (src.base_cols() == sc && src.base_rows() == sr) {
                    const In* p = src.data();
                    for_each_span(sr * sc, [&](uint64_t begin, uint64_t end) {
                        apply_span<R, In>(op, p + begin, td + begin, end - begin, sv, read.k, read.f);
                    });
                    done = true;
                }
            } else {
                const R z = apply<R>(op, convert_in<R>(read(0, 1)), sv);  // (0, 1) of a lower triangle: empty
                const auto* base = reinterpret_cast<const uint8_t*>(src.data());
                ParallelFor(0, sr, [&](size_t i) {
                    const uint64_t first = std::min<uint64_t>(src.has_diagonal() ? i : i + 1, sc);
                    R* zr = td + i * sc;
                    std::fill(zr, zr + first, z);
                    if (first < sc)
                        apply_span<R, In>(op, reinterpret_cast<const In*>(base + src.get_row_offset(i)), zr + first,
                                          sc - first, sv, read.k, read.f);
                });
                done = true;
            }
            if (done) return t->transpose();
        }
    }

    // Structured or transposed source: stored values in bulk, a tile of rows at a time
    // (math/RawRows.hpp), then the same per-element arithmetic as TypedReader. Writing a
    // structured operand out through get() per element made structured & | ^ ~ and / 5-10x
    // slower than NumPy.
    // (Bit sources for every result type: unpacking is the whole cost, and bit arithmetic
    // counts in int32, so R is never bool's own type.)
    if constexpr (has_raw_rows_v<In, Src> &&
                  (fast_pair || std::is_same_v<In, bool> || std::is_same_v<In, complex_half>)) {
        // A few long rows (a vector is one): read whole, then the arithmetic over spans in parallel
        // (by rows, a 1 x 2^20 bool vector * 2.5 ran on one thread: 5 ms, NumPy 0.6).
        if (rows < 32 && rows * cols >= (uint64_t{1} << 16)) {
            // The buffer is operand-sized: a temporary matrix, placed like one (Adding Operations
            // §7); bits unpack to bytes.
            using Cell = std::conditional_t<std::is_same_v<In, bool>, uint8_t, In>;
            std::unique_ptr<DenseMatrix<Cell>> buf;
            {
                UninitializedStorage u;  // raw_rows writes every element
                buf = std::make_unique<DenseMatrix<Cell>>(rows, cols, std::string());
            }
            In* raw = reinterpret_cast<In*>(buf->data());
            if (raw_rows<In>(src, 0, rows, raw)) {
                read.view_rows(raw, 0, rows, cols, anti_src);
                for_each_span(rows * cols, [&](uint64_t begin, uint64_t end) {
                    apply_span<R, In>(op, raw + begin, dst + begin, end - begin, sv, read.k, read.f);
                });
                return out;
            }
        }
        // At least 32 tiles when there are rows for it: ParallelFor runs fewer items inline.
        const uint64_t TILE = std::clamp<uint64_t>(rows / 32, 1, 32);
        const uint64_t tiles = (rows + TILE - 1) / TILE;
        std::atomic<bool> ok{true};  // false for the same reason in every tile (a window, ...)
        ParallelFor(0, tiles, [&](size_t t) {
            const uint64_t r0 = t * TILE, r1 = std::min(rows, r0 + TILE);
            const core::PoolScratch<In> raw((r1 - r0) * cols);  // filled by raw_rows
            if (!raw_rows<In>(src, r0, r1, raw.get())) { ok = false; return; }
            read.view_rows(raw.get(), r0, r1, cols, anti_src);
            apply_span<R, In>(op, raw.get(), dst + r0 * cols, (r1 - r0) * cols, sv, read.k, read.f);
        });
        if (ok) return out;
    }

    for_each_block(rows, cols, [&](uint64_t idx, uint64_t i, uint64_t j) {
        dst[idx] = apply<R>(op, convert_in<R>(read(i, j)), sv);
    });
    return out;
}

// A dense complex source with a view (conjugation, a complex factor) in its storage layout (not
// transposed, not a window): each element through the view rule straight from storage, a
// 1024-element span at a time, then the span loop of the plain case. It went through the wide
// reader, a complex128 copy of the whole operand (x.conj() + 3 on 2^20 complex128: 14.5 ms, NumPy
// 1.3; the copy's page faults alone ~6 ms). Same values: the wide path rounds the
// same viewed value to R once.
template <typename R, typename In>
std::unique_ptr<MatrixBase> run_complex_view(const DenseMatrix<In>& m, ScalarOpKind op, const ScalarArg& s) {
    const uint64_t rows = m.rows(), cols = m.cols();
    const R sv = scalar_as<R>(s);
    std::unique_ptr<DenseMatrix<R>> out;
    {
        UninitializedStorage u;  // every element is written below
        out = std::make_unique<DenseMatrix<R>>(rows, cols, std::string());
    }
    const In* p = m.data();
    R* dst = out->data();
    const std::complex<double> f = m.get_scalar();
    const bool cj = m.is_conjugated();
    for_each_span(rows * cols, [&](uint64_t begin, uint64_t end) {
        constexpr uint64_t kChunk = 1024;
        R buf[kChunk];
        for (uint64_t q0 = begin; q0 < end; q0 += kChunk) {
            const uint64_t len = std::min(kChunk, end - q0);
            view_values(p + q0, 1, len, f, cj, buf);
            apply_span<R, R>(op, buf, dst + q0, len, sv, 1, 1.0);
        }
    });
    debug_trace::set_last("scalar.complex_view");
    return out;
}

// Generic (exact for |x| < 2^53): read through the virtual complex accessor, which applies
// views. Only for what has no typed reader below (windows of structured classes, lazy and
// closure classes); the atlas counts these calls as the `generic` path.
template <typename R>
inline R from_logical(std::complex<double> v, bool real_source = false) {
    if constexpr (std::is_integral_v<R>) {
        // A float or complex value into a signed integer: its real part cast directly, as the
        // typed float kernels and NumPy's astype (through int64, nan or 3e9 into int32 wrapped).
        if constexpr (std::is_signed_v<R>)
            if (real_source) return static_cast<R>(v.real());
        // uint8 / uint16 through int32, as NumPy on x86 and as the typed path (float -> int16 /
        // int32 -> uint): 3.8e12 into uint8 is 0, not 3.8e12 mod 256 (a vector's astype gave 164).
        if constexpr (sizeof(R) < 4)
            if (real_source) return static_cast<R>(static_cast<int32_t>(v.real()));
        return static_cast<R>(static_cast<int64_t>(v.real()));
    } else if constexpr (std::is_floating_point_v<R>) {
        return static_cast<R>(v.real());
    } else {
        using V = typename R::value_type;
        return R(static_cast<V>(v.real()), static_cast<V>(v.imag()));
    }
}

template <typename R>
std::unique_ptr<MatrixBase> run_virtual(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s) {
    const uint64_t rows = a.rows(), cols = a.cols();
    const R sv = scalar_as<R>(s);
    std::unique_ptr<DenseMatrix<R>> out;
    {
        // Every element is written below; skip zeroing the storage (not for bit rows: padding).
        std::optional<UninitializedStorage> u;
        if constexpr (!std::is_same_v<R, bool>) u.emplace();
        out = std::make_unique<DenseMatrix<R>>(rows, cols, std::string());
    }
    R* dst = out->data();
    const bool real_source = is_real_float_dtype(a.get_data_type()) || is_complex_dtype(a.get_data_type());
    for_each_block(rows, cols, [&](uint64_t idx, uint64_t i, uint64_t j) {
        dst[idx] = apply<R>(op, from_logical<R>(a.get_element_as_complex(i, j), real_source), sv);
    });
    return out;
}

// Every view of every class as a dense R matrix (no structure kept). The typed reader of
// ViewRead.cpp brings the operand to a plain wide matrix (int64 / float64 / complex128) with
// the view applied; the typed dense path narrows it to R. Only what has no typed reader
// (windows of structured classes, lazy and closure classes) reads through the virtual accessor.
template <typename R, typename W>
std::unique_ptr<MatrixBase> narrow_wide(const MatrixBase& wide, ScalarOpKind op, const ScalarArg& s) {
    const W* src = static_cast<const DenseMatrix<W>&>(wide).data();
    const uint64_t rows = wide.rows(), cols = wide.cols();
    const R sv = scalar_as<R>(s);
    std::unique_ptr<DenseMatrix<R>> out;
    {
        // Every element is written below; skip zeroing the storage (not for bit rows: padding).
        std::optional<UninitializedStorage> u;
        if constexpr (!std::is_same_v<R, bool>) u.emplace();
        out = std::make_unique<DenseMatrix<R>>(rows, cols, std::string());
    }
    R* dst = out->data();
    // complex128 wide values go to complex results only (run_generic picks W by R's kind), so
    // convert_in is the plain conversion here as well.
    for_each_span(rows * cols, [&](uint64_t begin, uint64_t end) {
        apply_span<R, W>(op, src + begin, dst + begin, end - begin, sv, 1, 1.0);
    });
    return out;
}

template <typename R>
std::unique_ptr<MatrixBase> run_generic(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s) {
    if constexpr (std::is_integral_v<R>) {
        // A float or complex operand into a signed integer, uint8 or uint16: its real part as
        // double, cast directly (from_logical's rule).
        // uint8 / uint16 too: through int32 (convert_in), not wrapped from int64.
        if constexpr (!std::is_same_v<R, bool> && !std::is_same_v<R, int64_t> && !std::is_same_v<R, uint32_t> &&
                      !std::is_same_v<R, uint64_t>) {
            if (is_real_float_dtype(a.get_data_type()) || is_complex_dtype(a.get_data_type())) {
                if (auto w = read_wide(a, WideKind::Float64)) return narrow_wide<R, double>(*w, op, s);
                return run_virtual<R>(a, op, s);
            }
        }
        if (auto w = read_wide(a, WideKind::Int64)) return narrow_wide<R, int64_t>(*w, op, s);
    } else if constexpr (std::is_floating_point_v<R>) {
        if (auto w = read_wide(a, WideKind::Float64)) return narrow_wide<R, double>(*w, op, s);
    } else {
        if (auto w = read_wide(a, WideKind::Complex128)) return narrow_wide<R, std::complex<double>>(*w, op, s);
    }
    return run_virtual<R>(a, op, s);
}

// Dispatch on the concrete input class for a fixed result type R. Part (compile memory, session
// 12: one float / complex result type took 3.4-3.7 GB): 0 every source class, 1 dense sources
// only, 2 structured ones only (the float / complex units are split so; ScalarOps routes by the
// source's structure). The generic fallback is in every part.
template <typename R, int Part = 0>
std::unique_ptr<MatrixBase> run_for_result(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s,
                                           bool keep_structure) {
    // Storage-tier integer types (review/features/TIERS.md) have typed paths only for the two
    // conversions every operation on them makes: widening into the compute type (uint8 -> int16,
    // uint16 -> int32, uint32 / uint64 -> int64) and narrowing back. A uint result unit reads only
    // its compute type; everything else is the generic bulk path.
    if constexpr (is_storage_tier_element_v<R>) {
        if constexpr (std::is_unsigned_v<R> && !std::is_same_v<R, bool>) {
            using C = std::conditional_t<sizeof(R) == 1, int16_t, std::conditional_t<sizeof(R) == 2, int32_t, int64_t>>;
            if (a.get_data_type() == dtype_of<C>::value && scalar::is_exact_int_factor(a.get_scalar())) {
                if (auto* m = dynamic_cast<const DenseMatrix<C>*>(&a)) return run<R, C>(*m, a, op, s, false, false, keep_structure);
                if (auto* m = dynamic_cast<const TriangularMatrix<C>*>(&a))
                    return run<R, C>(*m, a, op, s, true, m->has_diagonal(), keep_structure);
                if (auto* m = dynamic_cast<const DiagonalMatrix<C>*>(&a)) return run<R, C>(*m, a, op, s, false, false, keep_structure);
                if (auto* m = dynamic_cast<const IdentityMatrix<C>*>(&a); m && !a.is_subview())
                    return run<R, C>(*m, a, op, s, false, false, keep_structure);
                if (auto* m = dynamic_cast<const SymmetricMatrix<C>*>(&a)) return run<R, C>(*m, a, op, s, false, false, keep_structure);
            }
        }
        return run_generic<R>(a, op, s);
    } else {
    // Typed paths read the factor themselves: an exact integer factor for integer inputs, a
    // real factor for float32/float64 inputs (conjugation is a no-op on real values). Other
    // views (complex factors, bit with a factor) use the generic accessor.
    const std::complex<double> sc = a.get_scalar();
    const DataType dt = a.get_data_type();
    // (Conjugation is a no-op on integer values: an integer view with the flag is still plain;
    // -(D.conj() * -1) of an int diagonal came out dense lazily, diagonal eagerly.)
    // A non-finite factor on a class with structural zeros (I * inf, T * nan) and a dense result:
    // the generic reader (ViewRead's rows_as), which gives them 0 (ViewValue.hpp's
    // structural_zero). The typed readers multiply the stored zero by the
    // factor (nan). A kept structure keeps its empty part 0 anyway.
    const Structure st = a.get_structure();
    const bool structural = st == Structure::TRIANGULAR || st == Structure::DIAGONAL || st == Structure::IDENTITY;
    const bool nonfinite = !std::isfinite(sc.real()) || !std::isfinite(sc.imag());
    const bool dense_out = !(keep_structure && keeps_structural_zeros(op, s));
    const bool plain = (structural && nonfinite && dense_out) ? false
                     : sc == std::complex<double>(1.0, 0.0) ? (!a.is_conjugated() || !is_complex_dtype(dt))
                     : is_int_dtype(dt) ? scalar::is_exact_int_factor(sc)
                     : (is_real_float_dtype(dt) && sc.imag() == 0.0);
    // The storage-tier integer sources whose compute type is R (the widening conversion).
#define PYCAUSET_TRY_WIDENING(MAC)                                                     \
    if constexpr (std::is_same_v<R, int16_t>) { MAC(uint8_t) }                         \
    if constexpr (std::is_same_v<R, int32_t>) { MAC(uint16_t) }                        \
    if constexpr (std::is_same_v<R, int64_t>) { MAC(uint32_t) MAC(uint64_t) }
#define PYCAUSET_TRY_DENSE(T)                                                              \
    if (auto* m = dynamic_cast<const DenseMatrix<T>*>(&a); m && plain)                    \
        return run<R, T>(*m, a, op, s, false, false, keep_structure);
#define PYCAUSET_TRY_TRI(T)                                                                \
    if (auto* m = dynamic_cast<const TriangularMatrix<T>*>(&a); m && plain)               \
        return run<R, T>(*m, a, op, s, true, m->has_diagonal(), keep_structure);
    if constexpr (Part != 2) {
    PYCAUSET_TRY_DENSE(bool)
    PYCAUSET_TRY_DENSE(int8_t) PYCAUSET_TRY_DENSE(int16_t) PYCAUSET_TRY_DENSE(int32_t) PYCAUSET_TRY_DENSE(int64_t)
    PYCAUSET_TRY_DENSE(float) PYCAUSET_TRY_DENSE(double)
    PYCAUSET_TRY_WIDENING(PYCAUSET_TRY_DENSE)
    if constexpr (std::is_same_v<R, std::complex<float>> || std::is_same_v<R, std::complex<double>>) {
        // Complex inputs (complex results only): typed and contiguous instead of a full copy
        // through the wide reader (c + 1j was 5 ms for 1024 x 1024).
        PYCAUSET_TRY_DENSE(std::complex<float>) PYCAUSET_TRY_DENSE(std::complex<double>)
    }
    }  // Part != 2
    if constexpr (Part != 1) {
    if constexpr (std::is_same_v<R, std::complex<float>> || std::is_same_v<R, std::complex<double>>) {
        // Structured complex inputs: the typed bulk-tile path (they went through a full
        // complex128 copy and a per-element operator switch: 0.25x NumPy).
        PYCAUSET_TRY_TRI(std::complex<float>) PYCAUSET_TRY_TRI(std::complex<double>)
        // Complex diagonal and identity storage: their class kept where the op keeps zeros
        // (complex D / 3 is not a view, Smith's division; it came out dense, VERIFY 234).
        if (auto* m = dynamic_cast<const DiagonalMatrix<std::complex<float>>*>(&a); m && plain)
            return run<R, std::complex<float>>(*m, a, op, s, false, false, keep_structure);
        if (auto* m = dynamic_cast<const DiagonalMatrix<std::complex<double>>*>(&a); m && plain)
            return run<R, std::complex<double>>(*m, a, op, s, false, false, keep_structure);
        if (auto* m = dynamic_cast<const IdentityMatrix<std::complex<float>>*>(&a); m && plain && !a.is_subview())
            return run<R, std::complex<float>>(*m, a, op, s, false, false, keep_structure);
        if (auto* m = dynamic_cast<const IdentityMatrix<std::complex<double>>*>(&a); m && plain && !a.is_subview())
            return run<R, std::complex<double>>(*m, a, op, s, false, false, keep_structure);
        // Complex symmetric-family storage under a view (a factor, conjugation; `.T` of these
        // classes is one) into the same type: the typed reader applies the view to the stored
        // rows (TypedReader::view_rows). Through the wide reader, a complex128 copy of the whole
        // operand: complex64 (2.5 * H) * 1j at n = 1024 1.6 ms, NumPy 0.63, plain H 0.59.
        const bool complex_view = is_complex_dtype(dt) && !a.is_subview() && std::isfinite(sc.real()) &&
                                  std::isfinite(sc.imag());
        if (auto* m = dynamic_cast<const SymmetricMatrix<std::complex<float>>*>(&a);
            m && (plain || (complex_view && std::is_same_v<R, std::complex<float>>)))
            return run<R, std::complex<float>>(*m, a, op, s, false, false, keep_structure);
        // Real symmetric / antisymmetric storage times a complex scalar: complex, structure kept.
        if (auto* m = dynamic_cast<const SymmetricMatrix<double>*>(&a); m && plain)
            return run<R, double>(*m, a, op, s, false, false, keep_structure);
        if (auto* m = dynamic_cast<const SymmetricMatrix<float>*>(&a); m && plain)
            return run<R, float>(*m, a, op, s, false, false, keep_structure);
        if (auto* m = dynamic_cast<const SymmetricMatrix<std::complex<double>>*>(&a);
            m && (plain || (complex_view && std::is_same_v<R, std::complex<double>>)))
            return run<R, std::complex<double>>(*m, a, op, s, false, false, keep_structure);
    }
    PYCAUSET_TRY_TRI(bool)
    PYCAUSET_TRY_TRI(int8_t) PYCAUSET_TRY_TRI(int16_t) PYCAUSET_TRY_TRI(int32_t) PYCAUSET_TRY_TRI(int64_t)
    PYCAUSET_TRY_TRI(float) PYCAUSET_TRY_TRI(double)
    PYCAUSET_TRY_WIDENING(PYCAUSET_TRY_TRI)
    // Cast views k * C read as the triangular class they are (the same rules for the empty
    // triangle: 0 times the factor).
    if (auto* m = dynamic_cast<const BitScaledMatrix<int8_t>*>(&a); m && plain)
        return run<R, int8_t>(*m, a, op, s, true, m->has_diagonal(), keep_structure);
    if (auto* m = dynamic_cast<const BitScaledMatrix<int16_t>*>(&a); m && plain)
        return run<R, int16_t>(*m, a, op, s, true, m->has_diagonal(), keep_structure);
    if (auto* m = dynamic_cast<const BitScaledMatrix<int32_t>*>(&a); m && plain)
        return run<R, int32_t>(*m, a, op, s, true, m->has_diagonal(), keep_structure);
    if (auto* m = dynamic_cast<const BitScaledMatrix<double>*>(&a); m && plain)
        return run<R, double>(*m, a, op, s, true, m->has_diagonal(), keep_structure);
#define PYCAUSET_TRY_DIAG(T)                                                               \
    if (auto* m = dynamic_cast<const DiagonalMatrix<T>*>(&a); m && plain)                 \
        return run<R, T>(*m, a, op, s, false, false, keep_structure);
    PYCAUSET_TRY_DIAG(bool)
    PYCAUSET_TRY_DIAG(int8_t) PYCAUSET_TRY_DIAG(int16_t) PYCAUSET_TRY_DIAG(int32_t) PYCAUSET_TRY_DIAG(int64_t)
    PYCAUSET_TRY_DIAG(float) PYCAUSET_TRY_DIAG(double)
    PYCAUSET_TRY_WIDENING(PYCAUSET_TRY_DIAG)
#undef PYCAUSET_TRY_DIAG
    // An identity under a zero-preserving op that is not a factor view (an integer identity
    // * 0.5 or / 2, float64; I + 0): the diagonal of n values. It was a dense n x n result
    // (`pc.identity(n, dtype="int32") * 2` was 4 n^2 bytes; a bool identity's stayed one after
    // that: `pc.identity(n, dtype=bool) * 2.5` was 8 n^2 bytes).
#define PYCAUSET_TRY_IDENT(T)                                                              \
    if (auto* m = dynamic_cast<const IdentityMatrix<T>*>(&a); m && plain && !a.is_subview())  \
        return run<R, T>(*m, a, op, s, false, false, keep_structure);
    PYCAUSET_TRY_IDENT(bool)
    PYCAUSET_TRY_IDENT(int8_t) PYCAUSET_TRY_IDENT(int16_t) PYCAUSET_TRY_IDENT(int32_t) PYCAUSET_TRY_IDENT(int64_t)
    PYCAUSET_TRY_IDENT(float) PYCAUSET_TRY_IDENT(double)
    PYCAUSET_TRY_WIDENING(PYCAUSET_TRY_IDENT)
#undef PYCAUSET_TRY_IDENT
#define PYCAUSET_TRY_SYM(T)                                                                \
    if (auto* m = dynamic_cast<const SymmetricMatrix<T>*>(&a); m && plain && is_int_dtype(a.get_data_type())) \
        return run<R, T>(*m, a, op, s, false, false, keep_structure);
    PYCAUSET_TRY_SYM(int8_t) PYCAUSET_TRY_SYM(int16_t) PYCAUSET_TRY_SYM(int32_t) PYCAUSET_TRY_SYM(int64_t)
    PYCAUSET_TRY_WIDENING(PYCAUSET_TRY_SYM)
#undef PYCAUSET_TRY_SYM
    // A bool symmetric matrix (C | C.T) under any scalar op: symmetric, from its stored rows (it
    // went through the wide reader into a dense result: S * 2.5 was dense, 10 ms at n = 1024).
    if (auto* m = dynamic_cast<const SymmetricMatrix<bool>*>(&a); m && plain)
        return run<R, bool>(*m, a, op, s, false, false, keep_structure);
    // Real float symmetric / antisymmetric storage, real result: the packed result too (a float64
    // antisymmetric matrix / 3 was dense).
    // Only where the result is packed: run's dense fallback reads the antisymmetric diagonal as
    // stored 0 times the factor (-0.0 for a transposed one), the generic reader as +0.0.
    if constexpr (!(std::is_same_v<R, std::complex<float>> || std::is_same_v<R, std::complex<double>>)) {
        if (keep_structure && (a.get_structure() == Structure::SYMMETRIC || keeps_structural_zeros(op, s))) {
            if (auto* m = dynamic_cast<const SymmetricMatrix<double>*>(&a); m && plain)
                return run<R, double>(*m, a, op, s, false, false, keep_structure);
            if (auto* m = dynamic_cast<const SymmetricMatrix<float>*>(&a); m && plain)
                return run<R, float>(*m, a, op, s, false, false, keep_structure);
        }
        // A dense result from a symmetric / antisymmetric source without any view (the
        // antisymmetric diagonal is then the +0 the stored-rows reader gives, as the generic
        // reader's): the stored rows in bulk, one pass. The generic route copied it twice (a wide
        // copy, then the narrowing one): S @ S of float64 symmetric at n = 384 spent as long in
        // the conversions as in dgemm (0.4x NumPy).
        if (!keep_structure && a.get_scalar() == std::complex<double>(1.0, 0.0) && !a.is_conjugated() &&
            !a.is_transposed() && !a.is_subview()) {
            if (auto* m = dynamic_cast<const SymmetricMatrix<double>*>(&a))
                return run<R, double>(*m, a, op, s, false, false, false);
            if (auto* m = dynamic_cast<const SymmetricMatrix<float>*>(&a))
                return run<R, float>(*m, a, op, s, false, false, false);
        }
    }
    }  // Part != 1
#undef PYCAUSET_TRY_DENSE
#undef PYCAUSET_TRY_TRI
#undef PYCAUSET_TRY_WIDENING
    if constexpr ((std::is_same_v<R, std::complex<float>> || std::is_same_v<R, std::complex<double>>) && Part != 2) {
        if (!a.is_transposed() && !a.is_subview() && a.cols() == a.base_cols()) {
            if (auto* m = dynamic_cast<const DenseMatrix<std::complex<double>>*>(&a)) return run_complex_view<R>(*m, op, s);
            if (auto* m = dynamic_cast<const DenseMatrix<std::complex<float>>*>(&a)) return run_complex_view<R>(*m, op, s);
        }
    }
    return run_generic<R>(a, op, s);
    }  // not a storage-tier result
}

}  // namespace

}  // namespace pycauset
