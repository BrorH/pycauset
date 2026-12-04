// Comparisons for every dtype, structure and view (protocol: Adding Operations).
//
//   entry:      compare(a, b, op)
//   result:     a dense bool matrix of the broadcast shape
//   normaliser: each operand read in its kind's wide dtype (convert, the shared typed reader;
//               no copy for a plain dense operand already in it): bool / signed / unsigned up to
//               32 bits -> int64, uint64 -> uint64, real floats -> float64, complex -> complex128
//               (complex64 as itself: the kernel widens each value)
//   kernel:     one templated loop over the (row-broadcast) result, comparing exactly; against a
//               1 x 1 operand the matrix is read in its own dtype (compare_scalar)
// Internal to src/math: the kernels, compiled once per operator (Compare{Eq,Ne,Lt,Le,Gt,Ge}.cpp).
// Each defines `compiled_op(op)` before including this file; with_op instantiates only that
// operator. The entry, compare() in Compare.cpp, moves a 1 x 1 operand to the right first (so no
// unit needs the mirrored operator). One file for all six took 381 s and 6.8 GB to compile, three
// pairs 130 s and 2.8 GB each.
#pragma once
#include "pycauset/math/Compare.hpp"

#include <algorithm>
#include <bit>
#include <limits>
#include <cstring>
#include <atomic>
#include <complex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <optional>
#include <utility>

#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"
#include "pycauset/math/Normaliser.hpp"
#include "pycauset/math/RawRows.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/math/TileRead.hpp"
#include "pycauset/math/ViewValue.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/SymmetricMatrix.hpp"
#include "pycauset/matrix/DiagonalMatrix.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/matrix/BitClosureMatrix.hpp"

namespace pycauset {
namespace {

DataType wide_dtype(DataType d) {
    if (is_complex_dtype(d)) return DataType::COMPLEX_FLOAT64;
    if (is_real_float_dtype(d)) return DataType::FLOAT64;
    if (d == DataType::UINT64) return DataType::UINT64;
    return DataType::INT64;  // bool and every other integer fit int64
}

// The operand as a plain dense matrix of `dt` (itself when it already is one).
std::unique_ptr<MatrixBase> read_as(const MatrixBase& m, DataType dt, const MatrixBase*& out) {
    if (m.get_data_type() == dt && m.get_structure() == Structure::DENSE && is_plain(m) &&
        m.rows() == m.base_rows() && m.cols() == m.base_cols()) {
        out = &m;
        return nullptr;
    }
    auto h = convert(m, dt);
    out = h.get();
    return h;
}

// x op y, exactly. The operator is a template argument: chosen once outside a kernel's loop (a
// switch per element kept the loops scalar).
template <CompareOp O, typename X, typename Y>
inline bool cmp(X x, Y y) {
    if constexpr (std::is_integral_v<X> && std::is_integral_v<Y>) {
        // exact for signed with unsigned (std::cmp_*)
        if constexpr (O == CompareOp::Eq) return std::cmp_equal(x, y);
        else if constexpr (O == CompareOp::Ne) return std::cmp_not_equal(x, y);
        else if constexpr (O == CompareOp::Lt) return std::cmp_less(x, y);
        else if constexpr (O == CompareOp::Le) return std::cmp_less_equal(x, y);
        else if constexpr (O == CompareOp::Gt) return std::cmp_greater(x, y);
        else return std::cmp_greater_equal(x, y);
    } else if constexpr (std::is_same_v<X, std::complex<double>> || std::is_same_v<Y, std::complex<double>> ||
                         std::is_same_v<X, std::complex<float>> || std::is_same_v<Y, std::complex<float>>) {
        const std::complex<double> u(x), v(y);  // (complex64 widens exactly)
        // NumPy 2 orders complex numbers lexicographically (real part, then imaginary part).
        if constexpr (O == CompareOp::Eq) return u == v;
        else if constexpr (O == CompareOp::Ne) return u != v;
        else if constexpr (O == CompareOp::Lt) return u.real() < v.real() || (u.real() == v.real() && u.imag() < v.imag());
        else if constexpr (O == CompareOp::Le) return u.real() < v.real() || (u.real() == v.real() && u.imag() <= v.imag());
        else if constexpr (O == CompareOp::Gt) return u.real() > v.real() || (u.real() == v.real() && u.imag() > v.imag());
        else return u.real() > v.real() || (u.real() == v.real() && u.imag() >= v.imag());
    } else {
        const double u = static_cast<double>(x), v = static_cast<double>(y);  // an integer with a float: float64, as NumPy
        if constexpr (O == CompareOp::Eq) return u == v;
        else if constexpr (O == CompareOp::Ne) return u != v;
        else if constexpr (O == CompareOp::Lt) return u < v;
        else if constexpr (O == CompareOp::Le) return u <= v;
        else if constexpr (O == CompareOp::Gt) return u > v;
        else return u >= v;
    }
}

// (Only the operators this translation unit compiles, `compiled_op`; the entry routes each
// operator to its unit.)
template <typename F>
int with_op(CompareOp op, F&& f) {
    using C = CompareOp;
    switch (op) {
#define PYCAUSET_CMP_CASE(X) \
        case C::X: if constexpr (compiled_op(C::X)) return f(std::integral_constant<C, C::X>{}); break;
        PYCAUSET_CMP_CASE(Eq) PYCAUSET_CMP_CASE(Ne) PYCAUSET_CMP_CASE(Lt)
        PYCAUSET_CMP_CASE(Le) PYCAUSET_CMP_CASE(Gt) PYCAUSET_CMP_CASE(Ge)
#undef PYCAUSET_CMP_CASE
    }
    throw std::logic_error("compare: operator routed to the wrong unit");
}

// Bits of one row: w[j / 64] gets bit j % 64 when f(j). Whole words, written once. A full word:
// 64 results as 0 / 1 bytes (a loop the compiler vectorizes), then eight bytes packed into eight
// bits by one multiply (byte i of v lands in bit 56 + i of v * 0x0102040810204080; little-endian
// byte order). Packing one bit at a time ran int8 a == b at 0.27x NumPy.
static_assert(std::endian::native == std::endian::little, "row_bits packs little-endian bytes");
template <typename F>
inline void row_bits(uint64_t* w, uint64_t cols, F&& f) {
    alignas(8) uint8_t t[64];
    for (uint64_t j0 = 0; j0 < cols; j0 += 64) {
        const uint64_t n = std::min<uint64_t>(64, cols - j0);
        uint64_t word = 0;
        if (n == 64) {
            for (uint64_t b = 0; b < 64; ++b) t[b] = static_cast<uint8_t>(f(j0 + b));
            for (uint64_t k = 0; k < 8; ++k) {
                uint64_t v;
                std::memcpy(&v, t + 8 * k, 8);
                word |= ((v * 0x0102040810204080ULL) >> 56) << (8 * k);
            }
        } else {
            for (uint64_t b = 0; b < n; ++b) word |= static_cast<uint64_t>(f(j0 + b)) << b;
        }
        w[j0 / 64] = word;
    }
}

template <typename F>
auto with_wide(DataType dt, F&& f) {
    switch (dt) {
        case DataType::INT64: return f(int64_t{});
        case DataType::UINT64: return f(uint64_t{});
        case DataType::FLOAT64: return f(double{});
        default: return f(std::complex<double>{});
    }
}

// The general kernel's operand types: the wide ones, and complex64 as itself (cmp widens each
// value exactly; the complex128 copy of a 2^20-element operand was 0.5 ms of a 0.8 ms
// `X >= k`, NumPy 1.3).
DataType read_dtype(DataType d) { return d == DataType::COMPLEX_FLOAT32 ? d : wide_dtype(d); }
template <typename F>
auto with_read(DataType dt, F&& f) {
    if (dt == DataType::COMPLEX_FLOAT32) return f(std::complex<float>{});
    return with_wide(dt, std::forward<F>(f));
}

// with_wide for the 1 x 1 operand of a scalar unit: only the scalar types the unit compiles
// (kCompareUnit 1: float / complex k, CompareXxScalar.cpp; 2: integer k, CompareXxScalarInt.cpp;
// split for compile memory).
template <typename F>
auto with_unit_k(DataType dt, F&& f) {
    switch (dt) {
        case DataType::INT64: if constexpr (kCompareUnit != 1) return f(int64_t{}); break;
        case DataType::UINT64: if constexpr (kCompareUnit != 1) return f(uint64_t{}); break;
        case DataType::FLOAT64: if constexpr (kCompareUnit != 2) return f(double{}); break;
        default: if constexpr (kCompareUnit != 2) return f(std::complex<double>{}); break;
    }
    throw std::logic_error("compare: a scalar routed to the wrong unit");
}

uint64_t broadcast(uint64_t x, uint64_t y, const char* axis) {
    if (x == y || y == 1) return x;
    if (x == 1) return y;
    throw std::invalid_argument(std::string("comparison: operands could not be broadcast together (") + axis +
                                " " + std::to_string(x) + " vs " + std::to_string(y) + ")");
}

}  // namespace

static std::unique_ptr<MatrixBase> compare_dense(const MatrixBase& a, const MatrixBase& b, CompareOp op);
template <bool Unit = kScalarUnit>
static std::unique_ptr<MatrixBase> compare_bit_triangles(const MatrixBase& a, const MatrixBase& b, CompareOp op);

// The structure of a comparison (a bool triangle or diagonal), when f(0, 0) is False, i.e. the
// result is False wherever the operands' structures are zero (the results
// were dense; (C @ C) > 0, which pairs are joined by a 2-chain, is a triangle). With a scalar
// k: f(0, k) is computed by the same comparison on a 1 x 1 zero, and the matrix operand's
// triangle or diagonal is kept. With two matrices: !=, < and > are False where both are zero (the
// sum's zero pattern: triangle with triangle or diagonal, diagonal with diagonal).
template <bool Unit = kScalarUnit>
static std::unique_ptr<MatrixBase> compare_structured_scalar(const MatrixBase& m, const MatrixBase& k, CompareOp op, Structure st,
                                                              bool diag);

static std::unique_ptr<MatrixBase> compare_unit(const MatrixBase& a, const MatrixBase& b, CompareOp op) {
    // A matrix against a 1 x 1 operand: the operator's scalar unit (CompareXxScalar.cpp; the units
    // are split for compile memory, each compiling half of the kernels).
    if constexpr (!kScalarUnit) {
        if ((a.rows() == 1 && a.cols() == 1) != (b.rows() == 1 && b.cols() == 1)) return scalar_unit(a, b, op);
    }
    // Two transposed bit triangles: C.T op D.T = (C op D)^T, computed on the stored triangles and
    // returned as its transposed view (O(1)). Both were written out as transposed dense bits
    // first: C.T == D.T 0.35 ms at n = 1024, NumPy 0.11.
    {
        auto bit_t = [](const MatrixBase& m) {
            return dynamic_cast<const TriangularMatrix<bool>*>(&m) && m.is_transposed() && !m.is_subview() &&
                   m.get_scalar() == std::complex<double>(1.0, 0.0);
        };
        if (bit_t(a) && bit_t(b) && a.rows() == b.rows()) {
            auto r = compare_unit(*a.transposed_clone(), *b.transposed_clone(), op);
            return r->transposed_clone();
        }
    }
    // Two transposed dense operands of one shape (any dtype and view, no windows): X.T op Y.T =
    // (X op Y)^T, computed on the stored layouts and returned as its transposed view (O(1)), as
    // element-wise ops do. Both were read transposed through the wide tiles (complex64 X.T == Y.T
    // at n = 1024 5.0 ms, X == Y 1.3; int8 X.T < Y.T 0.31 ms, NumPy 0.11).
    {
        auto dense_t = [](const MatrixBase& m) {
            return m.get_structure() == Structure::DENSE && m.is_transposed() && !m.is_subview() && m.rows() * m.cols() > 1;
        };
        if (dense_t(a) && dense_t(b) && a.rows() == b.rows() && a.cols() == b.cols()) {
            auto r = compare_unit(*a.transposed_clone(), *b.transposed_clone(), op);
            return r->transposed_clone();
        }
    }
    // A transposed complex dense operand against a 1 x 1 one, the same way: X.T op k = (X op k)^T.
    // (The scalar kernels read real dtypes transposed themselves; a complex one was written out
    // transposed as complex128 first: complex128 X.T >= k at n = 1024 5.1 ms, X >= k 0.25.)
    {
        auto complex_t = [](const MatrixBase& m) {
            return m.get_structure() == Structure::DENSE && m.is_transposed() && !m.is_subview() && m.rows() * m.cols() > 1 &&
                   is_complex_dtype(m.get_data_type());
        };
        auto one = [](const MatrixBase& m) { return m.rows() == 1 && m.cols() == 1; };
        if (complex_t(a) && one(b)) return compare_unit(*a.transposed_clone(), b, op)->transposed_clone();
        if (complex_t(b) && one(a)) return compare_unit(a, *b.transposed_clone(), op)->transposed_clone();
    }
    if (auto t = compare_bit_triangles(a, b, op)) return t;
    using S = Structure;
    auto upper = [](const MatrixBase& m) { return m.get_structure() == S::TRIANGULAR && !m.is_transposed(); };
    auto diag_like = [](const MatrixBase& m) { return m.get_structure() == S::DIAGONAL || m.get_structure() == S::IDENTITY; };
    auto stores_diag = [&](const MatrixBase& m) {
        return diag_like(m) || (upper(m) && dynamic_cast<const TriangularMatrixBase&>(m).has_diagonal());
    };
    const bool sa = a.rows() == 1 && a.cols() == 1, sb = b.rows() == 1 && b.cols() == 1;
    // The result's structure first: kept where the comparison is False on the operands' zeros.
    S st = S::DENSE;
    bool diag = false;
    if (sa != sb) {
        const MatrixBase& m = sa ? b : a;
        if (m.rows() == m.cols() && (upper(m) || diag_like(m))) {
            auto zero = ObjectFactory::create_matrix(1, 1, m.get_data_type(), S::DENSE, std::string());
            const auto f0 = sa ? compare_dense(a, *zero, op) : compare_dense(*zero, b, op);
            if (f0->get_element_as_double(0, 0) == 0.0) {  // f(0, k) False: the zeros stay False
                st = diag_like(m) ? S::DIAGONAL : S::TRIANGULAR;
                diag = stores_diag(m);
            }
        }
    } else if (a.rows() == a.cols() && a.rows() == b.rows() && a.cols() == b.cols() &&
               (op == CompareOp::Ne || op == CompareOp::Lt || op == CompareOp::Gt)) {
        if (diag_like(a) && diag_like(b)) st = S::DIAGONAL;
        else if ((upper(a) || diag_like(a)) && (upper(b) || diag_like(b))) st = S::TRIANGULAR;
        diag = st != S::DENSE && (stores_diag(a) || stores_diag(b));
    }
    // A structured result against a scalar: computed in its own structure from the stored values
    // (it was computed dense and packed: (C @ C) > 0 at n = 4000 2.2 ms, a third of it the dense
    // pass; an identity >= 3 at n = 1024 1.7 ms, NumPy 0.4).
    if (st != S::DENSE && sb && !sa)
        if (auto r = compare_structured_scalar(a, b, op, st, diag)) return r;
    auto out = compare_dense(a, b, op);
    if (st == S::DENSE) return out;
    return pack_as(*out, st, diag);
}

// One stored row of a triangle (`row`: its bytes, `len` values of T) against k into the row's
// bits, each value read through `at` (the view's factor). An integer k the dtype holds (`in_t`)
// compares in the dtype as kk (vectorizes), as compare_scalar. A function template, not code in
// compare_structured_scalar's nested lambdas: MSVC resolved T there from another instantiation
// (CLAUDE.md).
template <CompareOp O, typename T, typename K, typename At>
static void triangle_scalar_row(const char* row, uint64_t* w, uint64_t len, bool in_t, T kk, K kv, const At& at) {
    const T* r = reinterpret_cast<const T*>(row);
    if constexpr (std::is_integral_v<T> && std::is_integral_v<K>) {
        if (in_t) {
            row_bits(w, len, [&](uint64_t j) { return cmp<O>(at(r[j]), kk); });
            return;
        }
    }
    (void)in_t;
    (void)kk;
    row_bits(w, len, [&](uint64_t j) { return cmp<O>(at(r[j]), kv); });
}

// m (an upper triangle or a diagonal / identity, as decided above) op the 1 x 1 k, into the
// result's structure st: a diagonal from m's diagonal (O(n)); a triangle from a plain
// TriangularMatrix<T>'s stored rows, each row's bits written straight into the bool triangle's
// row (same layout: has_diagonal = diag). Real dtypes; null otherwise (the dense path).
template <bool Unit>
static std::unique_ptr<MatrixBase> compare_structured_scalar(const MatrixBase& m, const MatrixBase& k, CompareOp op, Structure st,
                                                              bool diag) {
    if constexpr (!Unit) {
        return nullptr;
    } else {
    const DataType dt = m.get_data_type();
    if (dt == DataType::FLOAT16 || dt == DataType::BIT) return nullptr;
    // Complex values: the diagonal case only (a complex diagonal or identity >= k was compared
    // dense, n^2 complex128 values, then packed: 6 ms at n = 1024, NumPy 1.2).
    if (is_complex_dtype(dt) && (st != Structure::DIAGONAL || dt == DataType::COMPLEX_FLOAT16)) return nullptr;
    const MatrixBase* pk = nullptr;
    const auto hk = read_as(k, wide_dtype(k.get_data_type()), pk);
    const uint64_t n = m.rows();
    std::unique_ptr<MatrixBase> res;
    if (st == Structure::DIAGONAL) {
        // m's diagonal in its own wide type (uint64 through the int64 reader: the same bits),
        // compared exactly with k (a complex side: NumPy's lexicographic order, cmp).
        with_unit_k(pk->get_data_type(), [&](auto kt) {
            const auto kv = static_cast<const DenseMatrix<decltype(kt)>&>(*pk).data()[0];
            with_op(op, [&](auto oc) {
                constexpr CompareOp O = decltype(oc)::value;
                with_wide(wide_dtype(dt), [&](auto xt) {
                    using X = decltype(xt);
                    std::vector<X> d(n);
                    using R = std::conditional_t<std::is_same_v<X, uint64_t>, int64_t, X>;
                    if (!read_diagonal(m, reinterpret_cast<R*>(d.data()))) return 0;
                    auto out = std::make_unique<DiagonalMatrix<bool>>(n, std::string());
                    for (uint64_t i = 0; i < n; ++i) out->set(i, i, cmp<O>(d[i], kv));
                    debug_trace::set_last("cpu.compare.scalar_diagonal");
                    res = std::move(out);
                    return 0;
                });
                return 0;
            });
            return 0;
        });
        return res;
    }
    with_unit_k(pk->get_data_type(), [&](auto kt) {
        using K = decltype(kt);
        if constexpr (!std::is_same_v<K, std::complex<double>>) {
            const K kv = static_cast<const DenseMatrix<K>&>(*pk).data()[0];
            with_op(op, [&](auto oc) {
                constexpr CompareOp O = decltype(oc)::value;
                visit_dtype(dt, [&](auto tag) {
                    using T = typename decltype(tag)::type;
                    if constexpr (std::is_arithmetic_v<T> && !std::is_same_v<T, bool> && !is_storage_tier_element_v<T>) {
                        const auto* t = dynamic_cast<const TriangularMatrix<T>*>(&m);
                        // Plain, or under a factor compare_scalar applies in its loop (an exact
                        // integer one on integer storage, a real one a T holds on float storage): a
                        // scaled triangle was compared dense, then packed (float32 (2.5 * T) >= k
                        // at n = 1024 0.53 ms, NumPy 0.2).
                        const std::complex<double> fm = m.get_scalar();
                        const bool unit_f = fm == std::complex<double>(1.0, 0.0);  // (conjugation: real values)
                        const bool int_f = std::is_integral_v<T> && scalar::is_exact_int_factor(fm);
                        const bool real_f = std::is_floating_point_v<T> && fm.imag() == 0.0 && std::isfinite(fm.real()) &&
                                            static_cast<double>(static_cast<T>(fm.real())) == fm.real();
                        if (!t || m.is_subview() || m.is_transposed() || !(unit_f || int_f || real_f) ||
                            t->has_diagonal() != diag)
                            return;
                        [[maybe_unused]] const T ft = real_f ? static_cast<T>(fm.real()) : T(1);
                        [[maybe_unused]] const int64_t fi = int_f ? static_cast<int64_t>(fm.real()) : 1;
                        auto out = std::make_unique<TriangularMatrix<bool>>(n, std::string(), diag);
                        const auto* src = static_cast<const char*>(t->require_mapper()->get_data());
                        auto* dst = reinterpret_cast<char*>(out->data());
                        // An integer k the dtype holds compares in the dtype (vectorizes), as compare_scalar.
                        bool in_t = true;
                        T kk{};
                        if constexpr (std::is_integral_v<T> && std::is_integral_v<K>) {
                            in_t = std::in_range<T>(kv);
                            if (in_t) kk = static_cast<T>(kv);
                        }
                        // (The row in a function template, T deduced from kk: MSVC mis-resolves T in
                        // lambdas nested in generic ones.)
                        auto with_at = [&](auto at) {
                            ParallelFor(0, n, [&](size_t i) {
                                const uint64_t len = out->row_bits(i);
                                if (!len) return;
                                triangle_scalar_row<O>(src + t->get_row_offset(i),
                                                       reinterpret_cast<uint64_t*>(dst + out->get_row_offset(i)), len,
                                                       in_t, kk, kv, at);
                            });
                        };
                        if (unit_f) {
                            with_at([](auto v) { return v; });
                        } else if constexpr (std::is_floating_point_v<T>) {
                            with_at([ft](auto v) { using V = decltype(v); return static_cast<V>(v * static_cast<V>(ft)); });
                        } else {
                            with_at([fi](auto v) { using V = decltype(v); return scalar::wrap_scale<V>(v, fi); });
                        }
                        debug_trace::set_last("cpu.compare.scalar_triangle");
                        res = std::move(out);
                    }
                });
                return 0;
            });
        }
        return 0;
    });
    return res;
    }
}

// A matrix against a 1 x 1 operand k, read in the matrix's own dtype (no widened copy): a bool
// matrix by its words (f(0, k) and f(1, k) decide each bit), a real one in place or a tile of rows
// at a time (n = 4000 int32 triangle > 4: 0.049 s with the widened copy, NumPy 0.008 s).
// Null for the other cases (the general kernel).
template <bool Unit = kScalarUnit>
static std::unique_ptr<MatrixBase> compare_scalar(const MatrixBase& a, const MatrixBase& b, CompareOp op) {
    if constexpr (!Unit) {
        return nullptr;
    } else {
    const bool sa = a.rows() == 1 && a.cols() == 1, sb = b.rows() == 1 && b.cols() == 1;
    if (sa || !sb) return nullptr;  // (a 1 x 1 left operand is swapped to the right by compare())
    const MatrixBase& m = a;
    const MatrixBase& s = b;
    const CompareOp o = op;  // m o k
    const DataType dt = m.get_data_type();
    if (is_complex_dtype(dt) || dt == DataType::FLOAT16) return nullptr;
    const MatrixBase* ps = nullptr;
    const auto hs = read_as(s, wide_dtype(s.get_data_type()), ps);
    const uint64_t rows = m.rows(), cols = m.cols();
    auto out = std::make_unique<DenseMatrix<bool>>(rows, cols, std::string());
    uint64_t* words = out->data();
    const uint64_t stride = out->stride_bytes() / 8;
    debug_trace::set_last("cpu.compare.scalar");
    with_unit_k(ps->get_data_type(), [&](auto kt) {
        using K = decltype(kt);
        const K k = static_cast<const DenseMatrix<K>&>(*ps).data()[0];
        with_op(o, [&](auto oc) {
            constexpr CompareOp O = decltype(oc)::value;
            if (dt == DataType::BIT) {
                const bool f0 = cmp<O>(int64_t{0}, k), f1 = cmp<O>(int64_t{1}, k);
                if (!f0 && !f1) return 0;  // the new storage is zero
                std::unique_ptr<MatrixBase> h;
                const MatrixBase* pm = &m;
                if (!(dynamic_cast<const DenseMatrix<bool>*>(&m) && is_plain(m) && m.rows() == m.base_rows() &&
                      m.cols() == m.base_cols())) {
                    h = write_out(m);
                    pm = h.get();
                }
                const uint64_t* src = static_cast<const DenseMatrix<bool>&>(*pm).data();
                const uint64_t tail = cols % 64 ? (uint64_t{1} << (cols % 64)) - 1 : ~uint64_t{0};
                const uint64_t nw = (cols + 63) / 64;
                ParallelFor(0, rows, [&](size_t i) {
                    const uint64_t* x = src + i * stride;
                    uint64_t* w = words + i * stride;
                    for (uint64_t q = 0; q < nw; ++q) {
                        uint64_t v = (f1 ? x[q] : 0) | (f0 ? ~x[q] : 0);
                        if (q + 1 == nw) v &= tail;  // padding stays zero
                        w[q] = v;
                    }
                });
                return 0;
            }
            visit_dtype(dt, [&](auto tag) {
                using T = typename decltype(tag)::type;
                // (uint64: the one storage-tier dtype that reaches the kernels, with values from 2^63.)
                if constexpr (std::is_arithmetic_v<T> && !std::is_same_v<T, bool> &&
                              (!is_storage_tier_element_v<T> || std::is_same_v<T, uint64_t>)) {
                    // A symmetric / antisymmetric matrix, plain or under a factor (a real finite one on
                    // float storage, an exact integer one on integer storage: m.T of an antisymmetric
                    // matrix is m * -1): its stored upper rows hold every value. The upper triangle's
                    // bits from them, the lower one by 64 x 64 bit transposes (antisymmetric: the
                    // mirrored values' bits first, transposed down, then the upper rows'). Through the
                    // tile reader, which mirrors element by element: 0.4-0.58x NumPy at n = 1024
                    // (0.25x under a factor). The view rule's value as the tile reader's: the stored
                    // value times the factor in double, then T, which is the product in T when the
                    // factor is a T (the exact product of two floats fits a double: one rounding
                    // either way; other factors take the tile reader); integers wrap (NumPy's). The
                    // mirror commutes with either ((-v) f = -(v f), mod 2^bits too).
                    const std::complex<double> fm = m.get_scalar();
                    const bool unit_f = fm == std::complex<double>(1.0, 0.0);
                    const bool int_f = std::is_integral_v<T> && scalar::is_exact_int_factor(fm);
                    const bool real_f = std::is_floating_point_v<T> && fm.imag() == 0.0 && std::isfinite(fm.real()) &&
                                        static_cast<double>(static_cast<T>(fm.real())) == fm.real();
                    [[maybe_unused]] const T ft = real_f ? static_cast<T>(fm.real()) : T(1);
                    [[maybe_unused]] const int64_t fi = int_f ? static_cast<int64_t>(fm.real()) : 1;
                    if (const auto* sym = dynamic_cast<const SymmetricMatrix<T>*>(&m);
                        sym && !m.is_subview() && !m.is_transposed() && rows == cols &&
                        (sym->kind() == Structure::SYMMETRIC || sym->kind() == Structure::ANTISYMMETRIC) &&
                        (unit_f || int_f || real_f)) {
                        const bool anti = sym->kind() == Structure::ANTISYMMETRIC;
                        // The integer k the dtype holds compares in the dtype (as below: it vectorizes).
                        // `at`: the logical value of a stored upper value at its own place (one
                        // loop per form: the identity, a factor).
                        auto with_k = [&](auto kk, auto at) {
                            const auto* base = static_cast<const char*>(sym->require_mapper()->get_data());
                            // Row i's bits from column i on, the bits below column i kept. (Inner
                            // lambdas take `auto`: MSVC mis-resolves T in lambdas nested in generic ones.)
                            auto upper_row = [&](size_t i, auto value) {
                                const T* r = reinterpret_cast<const T*>(base + sym->get_row_offset(i));  // columns i ..
                                uint64_t* w = words + i * stride;
                                const uint64_t w0 = i / 64, e0 = std::min<uint64_t>(cols, (w0 + 1) * 64);
                                uint64_t word = w[w0] & ((uint64_t{1} << (i % 64)) - 1);
                                for (uint64_t j = i; j < e0; ++j) word |= static_cast<uint64_t>(cmp<O>(value(r[j - i], j == i), kk)) << (j % 64);
                                w[w0] = word;
                                if (e0 < cols) row_bits(w + w0 + 1, cols - e0, [&](uint64_t q) { return cmp<O>(value(r[e0 + q - i], false), kk); });
                            };
                            auto par = [](size_t count, auto&& f) { ParallelFor(0, count, f); };
                            if (anti) {
                                // The lower triangle: element (j, i) = mirror(stored(i, j)), j > i.
                                ParallelFor(0, rows, [&](size_t i) {
                                    // (the antisymmetric mirror, as SymmetricMatrix::mirror; hoisted out of its switch)
                                    upper_row(i, [&](auto v, bool on_diag) { using V = decltype(v); return on_diag ? V(0) : static_cast<V>(-at(v)); });
                                });
                                // Only the strict upper part is moved down: the diagonal is the upper pass's.
                                for (uint64_t i = 0; i < rows; ++i) words[i * stride + i / 64] &= ~(uint64_t{1} << (i % 64));
                                mirror_upper_bits(words, stride, rows, par);
                                for (uint64_t i = 0; i < rows; ++i) {  // the upper bits are rewritten below
                                    uint64_t* w = words + i * stride;
                                    const uint64_t w0 = i / 64;
                                    w[w0] &= (uint64_t{1} << (i % 64)) - 1;
                                    for (uint64_t q = w0 + 1; q < (cols + 63) / 64; ++q) w[q] = 0;
                                }
                            }
                            // The antisymmetric diagonal is +0 whatever is stored.
                            ParallelFor(0, rows, [&](size_t i) {
                                upper_row(i, [&](auto v, bool on_diag) { using V = decltype(v); return anti && on_diag ? V(0) : at(v); });
                            });
                            if (!anti) mirror_upper_bits(words, stride, rows, par);
                        };
                        auto with_at = [&](auto kk) {
                            if (unit_f) {
                                with_k(kk, [](auto v) { return v; });
                            } else if constexpr (std::is_floating_point_v<T>) {
                                with_k(kk, [ft](auto v) { using V = decltype(v); return static_cast<V>(v * static_cast<V>(ft)); });
                            } else {
                                with_k(kk, [fi](auto v) { using V = decltype(v); return scalar::wrap_scale<V>(v, fi); });
                            }
                        };
                        bool done_k = false;
                        if constexpr (std::is_integral_v<T> && std::is_integral_v<K>) {
                            if (std::in_range<T>(k)) { with_at(static_cast<T>(k)); done_k = true; }
                        }
                        if (!done_k) with_at(k);
                        debug_trace::set_last("cpu.compare.scalar_symmetric");
                        return 0;
                    }
                    std::unique_ptr<MatrixBase> h;
                    const T* x = nullptr;
                    const bool few_long = rows < 32 && cols >= (uint64_t{1} << 15);
                    // Under a factor the symmetric branch applies (an exact integer one on integer
                    // storage, a real one a T holds on float storage): read as stored, each value
                    // scaled in the loop as there (`at`). The view was written out whole first
                    // (float32 (2.5 * A) >= k at n = 1024 0.49 ms, NumPy 0.19; a triangle 0.53, a
                    // 2^20-element vector 0.44).
                    const bool scaled = !unit_f && (int_f || real_f) && !m.is_subview();
                    const auto* dm = dynamic_cast<const DenseMatrix<T>*>(&m);
                    const bool in_place = tile::plain_dense<T>(m) ||
                                          (scaled && dm && !m.is_transposed() && m.rows() == m.base_rows() &&
                                           m.cols() == m.base_cols());
                    const bool tiled = !in_place && tile::bulk_readable<T>(m, scaled) && !few_long;
                    if (!tiled) {
                        if (!in_place) h = convert(m, dt);
                        x = static_cast<const DenseMatrix<T>&>(h ? *h : m).data();
                    }
                    // Row i's columns [j0, j1) (j0 a multiple of 64) from its values xr, viewed by
                    // `at`. An integer scalar that fits the integer dtype compares in it (exact; the
                    // mixed int8-with-int64 compare did not vectorize: int8 A >= 2 at 0.25x NumPy).
                    // One outside it gives every element the same answer.
                    auto emit = [&](uint64_t i, const auto* xr, uint64_t j0, uint64_t j1, auto at) {  // (auto: MSVC mis-resolves T in a lambda nested in generic ones)
                        uint64_t* w = words + i * stride + j0 / 64;
                        const uint64_t len = j1 - j0;
                        if constexpr (std::is_integral_v<T> && std::is_integral_v<K>) {
                            if (std::in_range<T>(k)) {
                                const T kk = static_cast<T>(k);
                                row_bits(w, len, [&](uint64_t j) { return cmp<O>(at(xr[j0 + j]), kk); });
                            } else {
                                const bool all = cmp<O>(std::numeric_limits<T>::min(), k);
                                const uint64_t nw = (len + 63) / 64;
                                const uint64_t tail = len % 64 ? (uint64_t{1} << (len % 64)) - 1 : ~uint64_t{0};
                                for (uint64_t q = 0; q < nw; ++q) w[q] = all ? (q + 1 == nw ? tail : ~uint64_t{0}) : 0;
                            }
                        } else {
                            row_bits(w, len, [&](uint64_t j) { return cmp<O>(at(xr[j0 + j]), k); });
                        }
                    };
                    auto with_at = [&](auto at) {
                        if (x) {
                            tile::row_spans(rows, cols, [&](uint64_t i, uint64_t j0, uint64_t j1) { emit(i, x + i * cols, j0, j1, at); });
                            return;
                        }
                        const uint64_t tl = std::clamp<uint64_t>(rows / 32, 1, 32);
                        std::atomic<bool> ok{true};
                        ParallelFor(0, (rows + tl - 1) / tl, [&](size_t t) {
                            const uint64_t r0 = t * tl, r1 = std::min(rows, r0 + tl);
                            const core::PoolScratch<T> buf((r1 - r0) * cols);
                            if (!tile::read_tile<T>(m, r0, r1, buf.get())) { ok = false; return; }
                            for (uint64_t i = r0; i < r1; ++i) emit(i, buf.get() + (i - r0) * cols, 0, cols, at);
                        });
                        if (!ok) throw std::logic_error("compare: a bulk-readable operand could not be read");
                    };
                    if (!scaled || h) {
                        with_at([](auto v) { return v; });  // a written-out copy holds the viewed values
                    } else if constexpr (std::is_floating_point_v<T>) {
                        with_at([ft](auto v) { using V = decltype(v); return static_cast<V>(v * static_cast<V>(ft)); });
                    } else {
                        with_at([fi](auto v) { using V = decltype(v); return scalar::wrap_scale<V>(v, fi); });
                    }
                } else {
                    throw std::logic_error("compare: unexpected element type");
                }
                return 0;
            });
            return 0;
        });
        return 0;
    });
    return out;
    }
}

// Two whole, plain bool matrices of one shape, word by word (64 elements at a time): x op y for
// bits is Eq ~(x ^ y), Ne x ^ y, Lt ~x & y, Le ~x | y, Gt x & ~y, Ge x | ~y; the padding bits of a
// row's last word stay zero.
template <CompareOp O>
inline uint64_t bit_cmp(uint64_t u, uint64_t v) {
    if constexpr (O == CompareOp::Eq) return ~(u ^ v);
    else if constexpr (O == CompareOp::Ne) return u ^ v;
    else if constexpr (O == CompareOp::Lt) return ~u & v;
    else if constexpr (O == CompareOp::Le) return ~u | v;
    else if constexpr (O == CompareOp::Gt) return u & ~v;
    else return u | ~v;
}

static std::unique_ptr<MatrixBase> compare_bits(const MatrixBase& a, const MatrixBase& b, CompareOp op) {
    const auto& A = static_cast<const DenseMatrix<bool>&>(a);
    const auto& B = static_cast<const DenseMatrix<bool>&>(b);
    const uint64_t rows = a.rows(), cols = a.cols(), nw = (cols + 63) / 64;
    auto out = std::make_unique<DenseMatrix<bool>>(rows, cols, std::string());
    const uint64_t sa = A.stride_bytes() / 8, sb = B.stride_bytes() / 8, so = out->stride_bytes() / 8;
    const uint64_t* x = A.data();
    const uint64_t* y = B.data();
    uint64_t* z = out->data();
    const uint64_t tail = cols % 64 ? (uint64_t{1} << (cols % 64)) - 1 : ~uint64_t{0};
    debug_trace::set_last("cpu.compare.bits");
    with_op(op, [&](auto oc) {
        constexpr CompareOp O = decltype(oc)::value;
        ParallelForRange(0, rows, [&](size_t i0, size_t i1) {
            for (size_t i = i0; i < i1; ++i) {
                const uint64_t* xr = x + i * sa;
                const uint64_t* yr = y + i * sb;
                uint64_t* zr = z + i * so;
                for (uint64_t k = 0; k < nw; ++k) {
                    const uint64_t w = bit_cmp<O>(xr[k], yr[k]);
                    zr[k] = k + 1 == nw ? (w & tail) : w;
                }
            }
        }, 64);
        return 0;
    });
    return out;
}

// Two causal (upper bit triangular) matrices of one layout under != < >: False where both are
// zero, so the result is the same triangle, word by word over the packed rows (padding: ~u & v and
// u & ~v keep the zero padding). Null otherwise.
template <bool Unit>
static std::unique_ptr<MatrixBase> compare_bit_triangles(const MatrixBase& a, const MatrixBase& b, CompareOp op) {
    if constexpr (Unit) {
        return nullptr;
    } else {
    if (op != CompareOp::Ne && op != CompareOp::Lt && op != CompareOp::Gt) return nullptr;
    const auto* ta = dynamic_cast<const TriangularMatrix<bool>*>(&a);
    const auto* tb = dynamic_cast<const TriangularMatrix<bool>*>(&b);
    auto plain_upper = [](const MatrixBase& m) {
        return !m.is_transposed() && !m.is_subview() && m.get_scalar() == std::complex<double>(1.0, 0.0);
    };
    if (!ta || !tb || !plain_upper(a) || !plain_upper(b) || a.rows() != b.rows() ||
        ta->has_diagonal() != tb->has_diagonal())
        return nullptr;
    auto out = std::make_unique<TriangularMatrix<bool>>(a.rows(), std::string(), ta->has_diagonal());
    const size_t words = out->require_mapper()->get_data_size() / 8;
    if (ta->require_mapper()->get_data_size() < words * 8 || tb->require_mapper()->get_data_size() < words * 8)
        return nullptr;
    const uint64_t* x = ta->data();
    const uint64_t* y = tb->data();
    uint64_t* z = out->data();
    debug_trace::set_last("cpu.compare.triangular_bits");
    with_op(op, [&](auto oc) {
        constexpr CompareOp O = decltype(oc)::value;
        ParallelForRange(0, words, [&](size_t w0, size_t w1) {
            const uint64_t* __restrict xr = x;
            const uint64_t* __restrict yr = y;
            uint64_t* __restrict zr = z;
            for (size_t w = w0; w < w1; ++w) zr[w] = bit_cmp<O>(xr[w], yr[w]);
        });
        return 0;
    });
    return out;
    }
}

template <bool Unit = kScalarUnit>
static std::unique_ptr<MatrixBase> compare_kernels(const MatrixBase& a, const MatrixBase& b, CompareOp op);
template <bool Unit = kScalarUnit>
static std::unique_ptr<MatrixBase> compare_closure_pair(const MatrixBase& a, const MatrixBase& b, CompareOp op);

// Every value of `from` is one of `to` (the cast is exact), so comparing in `to` is NumPy's
// comparison in the common dtype: bool to any number, integers to wider integers (unsigned to
// a wider signed one too), integers of up to 16 / 32 bits to float32 / float64, float16 and
// float32 to wider floats. (int64 with float64, uint8 with int8 ...: neither holds the other;
// those compare in the 64-bit wide types.)
static bool widens_exactly(DataType from, DataType to) {
    auto bits = [](DataType d) -> int {
        switch (d) {
            case DataType::INT8: case DataType::UINT8: return 8;
            case DataType::INT16: case DataType::UINT16: return 16;
            case DataType::INT32: case DataType::UINT32: return 32;
            case DataType::INT64: case DataType::UINT64: return 64;
            default: return 0;
        }
    };
    const bool fi = is_int_dtype(from), ti = is_int_dtype(to);
    if (is_complex_dtype(from) || is_complex_dtype(to) || to == DataType::FLOAT16 || to == DataType::BIT) return false;
    if (from == DataType::BIT) return true;
    if (fi && ti) {
        if (bits(to) <= bits(from)) return false;
        return is_signed_int_dtype(to) || !is_signed_int_dtype(from);
    }
    if (fi && to == DataType::FLOAT32) return bits(from) <= 16;
    if (fi && to == DataType::FLOAT64) return bits(from) <= 32;
    if (from == DataType::FLOAT16) return to == DataType::FLOAT32 || to == DataType::FLOAT64;
    if (from == DataType::FLOAT32) return to == DataType::FLOAT64;
    return false;
}

// The comparison entry's normaliser (N.1b step 2): operands of the full shape are brought to forms
// the kernels read in bulk (a view over causal bits packed: read through the view, X < Y of two
// C + C.T closures took 8.9 ms at n = 2000, NumPy 1.9), and of two dtypes where one holds the
// other the narrower is converted, keeping its structure (int32 < float64 converted both to the
// 64-bit wide types: 5.9 ms, NumPy 3.7). A 1 x 1 operand goes to the scalar kernel
// as it is.
static std::unique_ptr<MatrixBase> compare_dense(const MatrixBase& a0, const MatrixBase& b0, CompareOp op) {
    const bool scalar_pair = (a0.rows() == 1 && a0.cols() == 1) || (b0.rows() == 1 && b0.cols() == 1);
    if (scalar_pair) return compare_kernels(a0, b0, op);
    if (auto r = compare_closure_pair(a0, b0, op)) return r;
    const Operand na = rows_operand(a0), nb = rows_operand(b0);
    std::unique_ptr<MatrixBase> ca, cb;
    const DataType ta = na->get_data_type(), tb = nb->get_data_type();
    if (ta != tb) {
        if (widens_exactly(ta, tb)) ca = convert(*na, tb, Keep::Structure);
        else if (widens_exactly(tb, ta)) cb = convert(*nb, ta, Keep::Structure);
    }
    return compare_kernels(ca ? *ca : *na, cb ? *cb : *nb, op);
}

// Two symmetric matrices of one real dtype (SYMMETRIC kind, no view, one size): x op y is
// symmetric, so the stored upper rows are compared from the packed storage and the lower triangle
// is the upper's transpose, 64 x 64 bit blocks. Through the tile reader (which mirrors the lower
// triangle element by element) X == Y of two packed C + C.T took 8.4 ms at n = 2000, NumPy 1.6.
// Null outside that.
// Float storage with real, finite factors too (2.5 S == 2.5 T): the viewed values, double(x) * f
// (the view rule for real storage, ViewValue.hpp), compared in double as the tile reader compares
// them (float32 at n = 1024 3.9 ms through the tiles, NumPy 0.35).
// Two antisymmetric matrices likewise (`.T` is the factor -1): below the diagonal the values are
// the negated upper ones, and -u op -v is v op u (u op' v, op' the mirrored operator: exact for
// doubles, nan and signed zeros included), so the lower triangle is the transpose of the upper
// rows compared by op'; the diagonal is +0 op +0 (the tile reader: float32 2.5 K == 2.5 L at
// n = 1024 1.5 ms, NumPy 0.34). Integer antisymmetric pairs only without a factor (-(-128) wraps).
// Row i of a symmetric pair's result from column i on, by operator P (the bits below i kept: an
// antisymmetric lower part written before). `diag`: the diagonal's bit, 0 / 1 (an antisymmetric
// diagonal is +0 op +0, not the stored values), or -1 for the stored values compared. Scaled: the
// view rule's values for real storage, double(x) * f.
template <CompareOp P, typename T>
static void sym_pair_upper_row(const SymmetricMatrix<T>& sa, const SymmetricMatrix<T>& sb, const uint8_t* ab, const uint8_t* bb,
                               uint64_t* w, uint64_t i, uint64_t n, bool scaled, double fa, double fb, int diag) {
    const T* xr = reinterpret_cast<const T*>(ab + sa.get_row_offset(i));  // xr[j - i]: (i, j), j >= i
    const T* yr = reinterpret_cast<const T*>(bb + sb.get_row_offset(i));
    auto bit = [&](uint64_t j) {
        if (diag >= 0 && j == i) return diag == 1;
        if (scaled) return cmp<P>(static_cast<double>(xr[j - i]) * fa, static_cast<double>(yr[j - i]) * fb);
        return cmp<P>(xr[j - i], yr[j - i]);
    };
    const uint64_t w0 = i / 64, e0 = std::min<uint64_t>(n, (w0 + 1) * 64);
    uint64_t word = w[w0] & ((uint64_t{1} << (i % 64)) - 1);
    for (uint64_t j = i; j < e0; ++j) word |= static_cast<uint64_t>(bit(j)) << (j % 64);
    w[w0] = word;
    if (e0 < n) row_bits(w + w0 + 1, n - e0, [&](uint64_t q) { return bit(e0 + q); });
}

template <bool Unit = kScalarUnit>
static std::unique_ptr<MatrixBase> compare_symmetric_pair(const MatrixBase& a, const MatrixBase& b, CompareOp op) {
    if constexpr (Unit) {
        return nullptr;
    } else {
    const DataType dt = a.get_data_type();
    const bool fl = dt == DataType::FLOAT32 || dt == DataType::FLOAT64;
    const Structure kind = a.get_structure();
    auto plain_sym = [&](const MatrixBase& m) {
        const std::complex<double> f = m.get_scalar();
        const bool factor_ok = f == std::complex<double>(1.0, 0.0) ||
                               (fl && f.imag() == 0.0 && std::isfinite(f.real()));
        return (kind == Structure::SYMMETRIC || kind == Structure::ANTISYMMETRIC) && m.get_structure() == kind &&
               !(kind == Structure::ANTISYMMETRIC && m.is_transposed()) &&  // (transpose() folds -1 into the factor)
               !m.is_subview() && !m.is_conjugated() && factor_ok && m.get_data_type() == dt && m.rows() == a.rows() &&
               m.cols() == a.cols() && m.rows() == m.cols();
    };
    if (!plain_sym(a) || !plain_sym(b) || dt == DataType::FLOAT16 || is_complex_dtype(dt)) return nullptr;
    const bool anti = kind == Structure::ANTISYMMETRIC;
    const double fa = a.get_scalar().real(), fb = b.get_scalar().real();
    const bool scaled = fa != 1.0 || fb != 1.0;
    std::unique_ptr<MatrixBase> out;
    visit_dtype(dt, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (std::is_arithmetic_v<T> && !std::is_same_v<T, bool> && !is_storage_tier_element_v<T>) {  // bool: the bit kernels
            const auto* sa = dynamic_cast<const SymmetricMatrix<T>*>(&a);
            const auto* sb = dynamic_cast<const SymmetricMatrix<T>*>(&b);
            if (!sa || !sb) return;
            const uint64_t n = a.rows();
            auto res = std::make_unique<DenseMatrix<bool>>(n, n, std::string());
            uint64_t* words = res->data();
            const uint64_t stride = res->stride_bytes() / 8;
            const auto* ab = static_cast<const uint8_t*>(sa->require_mapper()->get_data());
            const auto* bb = static_cast<const uint8_t*>(sb->require_mapper()->get_data());
            debug_trace::set_last("cpu.compare.symmetric_pair");
            auto par = [](size_t count, auto&& f) { ParallelFor(0, count, f); };
            with_op(op, [&](auto oc) {
                constexpr CompareOp O = decltype(oc)::value;
                auto upper = [&](auto oc2, int diag) {
                    ParallelFor(0, n, [&](size_t i) {
                        sym_pair_upper_row<decltype(oc2)::value>(*sa, *sb, ab, bb, words + i * stride, i, n, scaled, fa, fb, diag);
                    });
                };
                if (anti) {
                    // The lower triangle: (j, i) = -(i, j) for j > i, so its bit is (i, j)'s by the
                    // mirrored operator, moved down; then the upper rows by the operator.
                    constexpr CompareOp M = O == CompareOp::Lt ? CompareOp::Gt : O == CompareOp::Gt ? CompareOp::Lt
                                          : O == CompareOp::Le ? CompareOp::Ge : O == CompareOp::Ge ? CompareOp::Le : O;
                    upper(std::integral_constant<CompareOp, M>{}, 0);
                    mirror_upper_bits(words, stride, n, par);
                    constexpr bool zero_op_zero = O == CompareOp::Eq || O == CompareOp::Le || O == CompareOp::Ge;
                    upper(oc, zero_op_zero ? 1 : 0);
                } else {
                    upper(oc, -1);
                    mirror_upper_bits(words, stride, n, par);
                }
                return 0;
            });
            out = std::move(res);
        }
    });
    return out;
    }
}

// Two C + C^T closures (unmaterialized, int32 / float64 cells, a real factor): the result is
// symmetric, and above the diagonal each pair of cells is one of four, picked by the two bits; a
// result word is (t00 & ~x & ~y) | (t01 & ~x & y) | (t10 & x & ~y) | (t11 & x & y) of the two
// bit words (each t all ones or none), the diagonal op(zero, zero), the lower triangle the upper's
// transpose. Packing both first cost two n^2 passes (X == Y 8.3 ms at n = 2000, NumPy 1.7; session
// 11). Null outside that (C - C^T: its lower cells are the mirror, not the transpose).
template <bool Unit>
static std::unique_ptr<MatrixBase> compare_closure_pair(const MatrixBase& a, const MatrixBase& b, CompareOp op) {
    if constexpr (Unit) {
        return nullptr;
    } else {
    struct Cells { double one, zero; const TriangularMatrix<bool>* bits; };
    auto cells_of = [](const MatrixBase& m) -> std::optional<Cells> {
        const std::complex<double> f = m.get_scalar();
        if (m.is_subview() || f.imag() != 0.0) return std::nullopt;
        auto from = [&](const auto* c) -> std::optional<Cells> {
            if (!c || c->is_materialized() || c->sign() < 0) return std::nullopt;
            auto logical = [&](auto raw) -> double {  // (the type from the parameter: CLAUDE.md's MSVC rule)
                using U = decltype(raw);
                double v = view_value(raw, f, false).real();
                if constexpr (std::is_integral_v<U>) {
                    if (scalar::is_exact_int_factor(f))
                        v = static_cast<double>(scalar::wrap_scale<U>(raw, static_cast<int64_t>(f.real())));
                }
                return v;
            };
            return Cells{logical(c->one()), logical(c->zero()), &c->bits()};
        };
        if (auto r = with_int_cells<BitClosure>(m, from)) return r;
        return from(dynamic_cast<const BitClosure<double>*>(&m));
    };
    if (a.rows() != b.rows() || a.cols() != b.cols() || a.rows() != a.cols()) return nullptr;
    const auto ca = cells_of(a), cb = cells_of(b);
    if (!ca || !cb) return nullptr;
    const uint64_t n = a.rows();
    auto out = std::make_unique<DenseMatrix<bool>>(n, n, std::string());
    uint64_t* words = out->data();
    const uint64_t stride = out->stride_bytes() / 8, nw = (n + 63) / 64;
    const auto* ab = reinterpret_cast<const uint8_t*>(ca->bits->data());
    const auto* bb = reinterpret_cast<const uint8_t*>(cb->bits->data());
    debug_trace::set_last("cpu.compare.closure_pair");
    with_op(op, [&](auto oc) {
        constexpr CompareOp O = decltype(oc)::value;
        const uint64_t t00 = cmp<O>(ca->zero, cb->zero) ? ~uint64_t{0} : 0, t01 = cmp<O>(ca->zero, cb->one) ? ~uint64_t{0} : 0;
        const uint64_t t10 = cmp<O>(ca->one, cb->zero) ? ~uint64_t{0} : 0, t11 = cmp<O>(ca->one, cb->one) ? ~uint64_t{0} : 0;
        const bool diag = cmp<O>(ca->zero, cb->zero);  // C + C^T has `zero` on its diagonal
        ParallelFor(0, n, [&](size_t i) {
            const uint64_t fc = i + 1, len = ca->bits->row_bits(i), sw = (len + 63) / 64;
            const auto* wa = reinterpret_cast<const uint64_t*>(ab + ca->bits->get_row_offset(i));
            const auto* wb = reinterpret_cast<const uint64_t*>(bb + cb->bits->get_row_offset(i));
            uint64_t* o = words + i * stride;
            auto at = [&](const uint64_t* w, uint64_t c) -> uint64_t {  // the row's bits for columns c .. c + 63
                if (c >= fc) return bits64_at(w, sw, c - fc);
                return fc - c < 64 ? bits64_at(w, sw, 0) << (fc - c) : 0;
            };
            for (uint64_t q = 0; q < nw; ++q) {
                const uint64_t c = 64 * q;
                if (c + 64 <= fc) {
                    o[q] = 0;
                    continue;
                }
                const uint64_t x = at(wa, c), y = at(wb, c);
                uint64_t v = (t00 & ~x & ~y) | (t01 & ~x & y) | (t10 & x & ~y) | (t11 & x & y);
                // Only columns i + 1 .. n - 1 (above the diagonal and inside the row).
                if (fc > c) v &= ~uint64_t{0} << (fc - c);
                if (c + 64 > n) v &= (uint64_t{1} << (n - c)) - 1;
                o[q] = v;
            }
            if (diag) o[i / 64] |= uint64_t{1} << (i % 64);
        });
        return 0;
    });
    mirror_upper_bits(words, stride, n, [](size_t count, auto&& f) { ParallelFor(0, count, f); });
    return out;
    }
}

// Two diagonal-class operands (diagonal, identity) of one square shape: every cell off the
// diagonal is op(zero_a, zero_b) of the two logical zeros, the diagonal elementwise; both read
// through the typed readers (the general kernel's element rules). The general kernel wrote both
// out as n x n 64-bit matrices: I == I uint8 at n = 1024 1.9 ms, NumPy 0.11.
// Not uint64 (no typed reader holds its values), and finite factors only: the row reader reads a
// structural zero of an infinite view as 0 (User Guide: structural zeros), the general kernel's
// conversion as 0 * inf = nan (review NEXT §6: the two disagree; this rule does not decide it).
// (A function template per wide-type pair, not lambdas nested in the dtype visits: MSVC and
// Clang resolved the inner one's types from another instantiation; CLAUDE.md. Static, as every
// function here: each unit compiles its own operator, and one shared instantiation would serve
// every unit's calls with the operator of whichever unit the linker kept.)
template <typename X, typename Y>
static std::unique_ptr<MatrixBase> diagonal_pair_t(const MatrixBase& a, const MatrixBase& b, CompareOp op) {
    const uint64_t n = a.rows();
    std::vector<X> xd(n), xr(n);
    std::vector<Y> yd(n), yr(n);
    if (!read_diagonal(a, xd.data()) || !read_diagonal(b, yd.data()) || !read_rows(a, 0, 1, xr.data()) ||
        !read_rows(b, 0, 1, yr.data()))
        return nullptr;
    auto out = std::make_unique<DenseMatrix<bool>>(n, n, std::string());
    uint64_t* words = out->data();
    const uint64_t stride = out->stride_bytes() / 8, nw = (n + 63) / 64;
    const uint64_t tail = n % 64 ? (uint64_t{1} << (n % 64)) - 1 : ~uint64_t{0};
    uint64_t fill = 0;
    std::vector<uint8_t> on(n);
    with_op(op, [&](auto oc) {
        constexpr CompareOp O = decltype(oc)::value;
        fill = cmp<O>(xr[1], yr[1]) ? ~uint64_t{0} : 0;  // (0, 1): off the diagonal
        for (uint64_t i = 0; i < n; ++i) on[i] = cmp<O>(xd[i], yd[i]) ? 1 : 0;
        return 0;
    });
    ParallelFor(0, n, [&](size_t i) {
        uint64_t* w = words + i * stride;
        if (fill) {
            for (uint64_t q = 0; q + 1 < nw; ++q) w[q] = fill;
            w[nw - 1] = fill & tail;
        }
        const uint64_t bit = uint64_t{1} << (i % 64);
        if (on[i]) w[i / 64] |= bit;
        else w[i / 64] &= ~bit;
    });
    return out;
}

template <bool Unit = kScalarUnit>
static std::unique_ptr<MatrixBase> compare_diagonal_pair(const MatrixBase& a, const MatrixBase& b, CompareOp op) {
    if constexpr (Unit) {
        return nullptr;
    } else {
    auto diag = [](const MatrixBase& m) {
        const Structure st = m.get_structure();
        const std::complex<double> f = m.get_scalar();
        return (st == Structure::DIAGONAL || st == Structure::IDENTITY) && !m.is_subview() &&
               std::isfinite(f.real()) && std::isfinite(f.imag()) &&
               m.get_data_type() != DataType::UINT64 && m.rows() == m.cols();
    };
    if (!diag(a) || !diag(b) || a.rows() != b.rows() || a.rows() < 2) return nullptr;
    // The wide types (wide_dtype): int64, float64 or complex128 (uint64 excluded above).
    auto kind = [](DataType d) {
        const DataType w = wide_dtype(d);
        return w == DataType::INT64 ? 0 : w == DataType::FLOAT64 ? 1 : 2;
    };
    using C = std::complex<double>;
    std::unique_ptr<MatrixBase> res;
    switch (kind(a.get_data_type()) * 3 + kind(b.get_data_type())) {
        case 0: res = diagonal_pair_t<int64_t, int64_t>(a, b, op); break;
        case 1: res = diagonal_pair_t<int64_t, double>(a, b, op); break;
        case 2: res = diagonal_pair_t<int64_t, C>(a, b, op); break;
        case 3: res = diagonal_pair_t<double, int64_t>(a, b, op); break;
        case 4: res = diagonal_pair_t<double, double>(a, b, op); break;
        case 5: res = diagonal_pair_t<double, C>(a, b, op); break;
        case 6: res = diagonal_pair_t<C, int64_t>(a, b, op); break;
        case 7: res = diagonal_pair_t<C, double>(a, b, op); break;
        default: res = diagonal_pair_t<C, C>(a, b, op); break;
    }
    if (res) debug_trace::set_last("cpu.compare.diagonal_pair");
    return res;
    }
}

// Two row-readable operands of the result's shape, of any dtypes the typed row reader holds
// (not uint64), finite factors: tiles of rows of each read in the wide type (int64, float64 or
// complex128: the general kernel's values, ViewRead's element rules) and compared per tile. The
// general kernel wrote both operands out whole first: complex32 triangle == triangle at n = 1024
// 25 ms, NumPy's complex64 1.8. Tiles of at most 4K elements (heap buffers).
template <typename X, typename Y>
static bool compare_wide_tiles_t(const MatrixBase& a, const MatrixBase& b, CompareOp op, DenseMatrix<bool>& out) {
    const uint64_t rows = out.rows(), cols = out.cols();
    uint64_t* words = out.data();
    const uint64_t stride = out.stride_bytes() / 8;
    const uint64_t tl = std::clamp<uint64_t>(std::min<uint64_t>(rows / 32, 4096 / std::max<uint64_t>(cols, 1)), 1, 64);
    std::atomic<bool> ok{true};
    with_op(op, [&](auto oc) {
        constexpr CompareOp O = decltype(oc)::value;
        ParallelFor(0, (rows + tl - 1) / tl, [&](size_t t) {
            const uint64_t r0 = t * tl, r1 = std::min(rows, r0 + tl), len = (r1 - r0) * cols;
            const core::PoolScratch<X> xa(len);
            const core::PoolScratch<Y> xb(len);
            if (!read_rows(a, r0, r1, xa.get()) || !read_rows(b, r0, r1, xb.get())) {
                ok = false;
                return;
            }
            for (uint64_t i = r0; i < r1; ++i) {
                const X* x = xa.get() + (i - r0) * cols;
                const Y* y = xb.get() + (i - r0) * cols;
                row_bits(words + i * stride, cols, [&](uint64_t j) { return cmp<O>(x[j], y[j]); });
            }
        });
        return 0;
    });
    return ok;
}

static bool compare_wide_tiles(const MatrixBase& a, const MatrixBase& b, CompareOp op, DenseMatrix<bool>& out) {
    auto fits = [&](const MatrixBase& m) {
        const std::complex<double> f = m.get_scalar();
        return m.rows() == out.rows() && m.cols() == out.cols() && m.get_data_type() != DataType::UINT64 &&
               std::isfinite(f.real()) && std::isfinite(f.imag()) && rows_readable(m);
    };
    if (!fits(a) || !fits(b)) return false;
    auto kind = [](DataType d) {
        const DataType w = wide_dtype(d);
        return w == DataType::INT64 ? 0 : w == DataType::FLOAT64 ? 1 : 2;
    };
    using C = std::complex<double>;
    switch (kind(a.get_data_type()) * 3 + kind(b.get_data_type())) {
        case 0: return compare_wide_tiles_t<int64_t, int64_t>(a, b, op, out);
        case 1: return compare_wide_tiles_t<int64_t, double>(a, b, op, out);
        case 2: return compare_wide_tiles_t<int64_t, C>(a, b, op, out);
        case 3: return compare_wide_tiles_t<double, int64_t>(a, b, op, out);
        case 4: return compare_wide_tiles_t<double, double>(a, b, op, out);
        case 5: return compare_wide_tiles_t<double, C>(a, b, op, out);
        case 6: return compare_wide_tiles_t<C, int64_t>(a, b, op, out);
        case 7: return compare_wide_tiles_t<C, double>(a, b, op, out);
        default: return compare_wide_tiles_t<C, C>(a, b, op, out);
    }
}

// A closure C +- C^T (unmaterialized, real cells and factor) against a scalar k: above the
// diagonal every value is the view of `one` (C's bit set) or `zero`, below it their mirrors
// (negated for C - C^T), on the diagonal `zero` (0 for C - C^T). So each result word is a word of
// C's bits, of C^T's, their complement, all ones or none, as five comparisons decide: C and C^T
// as dense bits (the bit conversions), then word operations. It compared n^2 viewed elements:
// (C + C.T) * 2.5 >= 1 2.7 ms at n = 1024, NumPy's 0.3-0.7.
template <bool Unit = kScalarUnit>
static std::unique_ptr<MatrixBase> closure_compare_scalar(const MatrixBase& a, const MatrixBase& b, CompareOp op) {
    if constexpr (!Unit) {
        return nullptr;
    } else {
    if ((a.rows() == 1 && a.cols() == 1) || b.rows() != 1 || b.cols() != 1) return nullptr;
    const auto* cl = dynamic_cast<const BitClosureMatrix*>(&a);
    if (!cl || cl->is_materialized() || a.is_subview() || a.rows() == 0 || is_complex_dtype(a.get_data_type()))
        return nullptr;
    const std::complex<double> f0 = a.get_scalar();
    if (f0.imag() != 0.0) return nullptr;
    const bool anti = cl->sign() < 0;
    const std::complex<double> f = (a.is_transposed() && anti) ? -f0 : f0;  // (as the closure pair kernel)
    // The two stored values through the view (integer cells: exact in double below 2^53).
    std::optional<std::pair<double, double>> vals;
    auto take = [&](const auto* c) -> bool {
        if (!c) return false;
        vals = std::make_pair(view_value(c->one(), f, false).real(), view_value(c->zero(), f, false).real());
        return true;
    };
    if (!with_int_cells<BitClosure>(a, take)) take(dynamic_cast<const BitClosure<double>*>(&a));
    if (!vals) return nullptr;
    const double v1 = vals->first, v0 = vals->second;
    const double w1 = anti ? -v1 : v1, w0 = anti ? -v0 : v0, vd = anti ? 0.0 : v0;
    const MatrixBase* pk = nullptr;
    const auto hk = read_as(b, wide_dtype(b.get_data_type()), pk);
    bool r1 = false, r0 = false, s1 = false, s0 = false, rd = false, ok = false;
    with_unit_k(pk->get_data_type(), [&](auto kt) {
        using K = decltype(kt);
        if constexpr (!std::is_same_v<K, std::complex<double>>) {
            const K kv = static_cast<const DenseMatrix<K>&>(*pk).data()[0];
            if constexpr (std::is_signed_v<K> && std::is_integral_v<K>) {
                if (kv > (int64_t{1} << 53) || kv < -(int64_t{1} << 53)) return 0;  // inexact in double
            } else if constexpr (std::is_integral_v<K>) {
                if (kv > (uint64_t{1} << 53)) return 0;
            }
            with_op(op, [&](auto oc) {
                constexpr CompareOp O = decltype(oc)::value;
                r1 = cmp<O>(v1, kv), r0 = cmp<O>(v0, kv), s1 = cmp<O>(w1, kv), s0 = cmp<O>(w0, kv), rd = cmp<O>(vd, kv);
                return 0;
            });
            ok = true;
        }
        return 0;
    });
    if (!ok) return nullptr;
    const uint64_t n = a.rows();
    const auto& bits = cl->bits();
    auto U = convert(bits, DataType::BIT, Keep::Dense);                      // C
    auto L = convert(*bits.transposed_clone(), DataType::BIT, Keep::Dense);  // C^T
    const auto* ub = dynamic_cast<const DenseMatrix<bool>*>(U.get());
    const auto* lb = dynamic_cast<const DenseMatrix<bool>*>(L.get());
    if (!ub || !lb) return nullptr;
    auto out = std::make_unique<DenseMatrix<bool>>(n, n, std::string());
    const uint64_t stride = out->stride_bytes() / 8;
    if (ub->stride_bytes() / 8 != stride || lb->stride_bytes() / 8 != stride) return nullptr;
    const uint64_t* uw = ub->data();
    const uint64_t* lw = lb->data();
    uint64_t* ow = out->data();
    const uint64_t words = (n + 63) / 64;
    auto sel = [](bool t1, bool t0, uint64_t x) -> uint64_t { return t1 ? (t0 ? ~uint64_t{0} : x) : (t0 ? ~x : 0); };
    ParallelFor(0, n, [&](size_t i) {
        for (uint64_t q = 0; q < words; ++q) {
            const uint64_t c0 = 64 * q;
            const uint64_t below = i >= c0 + 64 ? ~uint64_t{0} : (i <= c0 ? 0 : (uint64_t{1} << (i - c0)) - 1);  // columns < i
            const uint64_t above = i + 1 >= c0 + 64 ? 0 : (i + 1 <= c0 ? ~uint64_t{0} : ~((uint64_t{1} << (i + 1 - c0)) - 1));
            uint64_t w = (sel(r1, r0, uw[i * stride + q]) & above) | (sel(s1, s0, lw[i * stride + q]) & below);
            if (rd && i >= c0 && i < c0 + 64) w |= uint64_t{1} << (i - c0);
            if (q + 1 == words && n % 64) w &= (uint64_t{1} << (n % 64)) - 1;
            ow[i * stride + q] = w;
        }
    });
    debug_trace::set_last("cpu.compare.closure_scalar");
    return out;
    }
}

// Two bulk-readable operands of one integer or real float dtype T and the result's shape: a tile
// of rows of each, read and compared in the dtype. `viewed` (float T under real, finite factors):
// the tiles hold the stored values and each element goes through the view rule. A function
// template with T as its parameter: as a loop inside the dtype and operator lambdas of
// compare_kernels (T an alias of the outer lambda) it crashed the VS 18 compilers (C1001).
template <typename T>
static bool compare_same_tiles(const MatrixBase& a, const MatrixBase& b, CompareOp op, bool viewed, DenseMatrix<bool>& out) {
    const uint64_t rows = out.rows(), cols = out.cols();
    const std::complex<double> fa = a.get_scalar(), fb = b.get_scalar();
    uint64_t* words = out.data();
    const uint64_t stride = out.stride_bytes() / 8;
    const uint64_t tl = std::clamp<uint64_t>(rows / 32, 1, 32);
    std::atomic<bool> ok{true};
    with_op(op, [&](auto oc) {
        constexpr CompareOp O = decltype(oc)::value;
        ParallelFor(0, (rows + tl - 1) / tl, [&](size_t t) {
            const uint64_t r0 = t * tl, r1 = std::min(rows, r0 + tl), len = (r1 - r0) * cols;
            const core::PoolScratch<T> xa(len);
            const core::PoolScratch<T> xb(len);
            if (!tile::read_tile<T>(a, r0, r1, xa.get()) || !tile::read_tile<T>(b, r0, r1, xb.get())) {
                ok = false;
                return;
            }
            for (uint64_t i = r0; i < r1; ++i) {
                const T* x = xa.get() + (i - r0) * cols;
                const T* y = xb.get() + (i - r0) * cols;
                if constexpr (std::is_floating_point_v<T>) {
                    if (viewed) {
                        row_bits(words + i * stride, cols, [&](uint64_t j) {
                            return cmp<O>(view_value(x[j], fa, false).real(), view_value(y[j], fb, false).real());
                        });
                        continue;
                    }
                }
                row_bits(words + i * stride, cols, [&](uint64_t j) { return cmp<O>(x[j], y[j]); });
            }
        });
        return 0;
    });
    return ok;
}

template <bool Unit>
static std::unique_ptr<MatrixBase> compare_kernels(const MatrixBase& a, const MatrixBase& b, CompareOp op) {
    const uint64_t rows = broadcast(a.rows(), b.rows(), "rows");
    const uint64_t cols = broadcast(a.cols(), b.cols(), "cols");
    if (auto cs = closure_compare_scalar(a, b, op)) return cs;
    if (auto fast = compare_scalar(a, b, op)) return fast;
    if (auto sym = compare_symmetric_pair(a, b, op)) return sym;
    if (auto dg = compare_diagonal_pair(a, b, op)) return dg;
    auto whole_plain = [](const MatrixBase& m) {
        return m.get_structure() == Structure::DENSE && is_plain(m) && m.rows() == m.base_rows() &&
               m.cols() == m.base_cols();
    };
    const DataType da = a.get_data_type();
    const bool same = da == b.get_data_type() && whole_plain(a) && whole_plain(b);
    // Two bool operands of one shape (views and triangles too: C.T, causal matrices) as packed
    // bits, word by word; the others were widened to int64 (C == C at n = 4000: 22 ms).
    auto unscaled = [](const MatrixBase& m) { return m.get_scalar() == std::complex<double>(1.0, 0.0); };
    if (da == DataType::BIT && b.get_data_type() == DataType::BIT && a.rows() == b.rows() && a.cols() == b.cols() &&
        unscaled(a) && unscaled(b)) {
        const auto ha = whole_plain(a) ? nullptr : write_out(a);
        const auto hb = whole_plain(b) ? nullptr : write_out(b);
        return compare_bits(ha ? *ha : a, hb ? *hb : b, op);
    }
    auto out = std::make_unique<DenseMatrix<bool>>(rows, cols, std::string());
    // Rows in parallel, written as packed words (a row of a bit matrix is whole words; the new
    // storage is zero). `set` would bump the storage version per element.
    auto run = [&](const auto* x, const auto* y, uint64_t ac, uint64_t bc, bool ar, bool br) {
        const bool acb = ac == 1, bcb = bc == 1;
        uint64_t* words = out->data();
        const uint64_t stride = out->stride_bytes() / 8;
        with_op(op, [&](auto oc) {
            constexpr CompareOp O = decltype(oc)::value;
            tile::row_spans(rows, cols, [&](uint64_t i, uint64_t j0, uint64_t j1) {
                const auto* xr = x + (ar ? 0 : i) * ac;
                const auto* yr = y + (br ? 0 : i) * bc;
                row_bits(words + i * stride + j0 / 64, j1 - j0,
                         [&](uint64_t j) { return cmp<O>(xr[acb ? 0 : j0 + j], yr[bcb ? 0 : j0 + j]); });
            });
            return 0;
        });
    };
    (void)same;
    // Two matrices of one shape (the scalar unit, CompareXxScalar.cpp, has a 1 x 1 operand: none
    // of these apply there and they are not compiled into it, to save compile memory).
    if constexpr (!Unit) {
    // Two plain dense operands of one integer or real float dtype compare in their own type
    // (exact; they were widened to 64 bits first: int8 a == b 3.9 ms vs NumPy 0.16 at n = 1024).
    bool done = false;
    if (same && da != DataType::BIT && da != DataType::FLOAT16 && !is_complex_dtype(da)) {
        visit_dtype(da, [&](auto tag) {
            using T = typename decltype(tag)::type;
            if constexpr (((std::is_integral_v<T> && !std::is_same_v<T, bool>) || std::is_floating_point_v<T>) && !is_storage_tier_element_v<T>) {
                run(static_cast<const DenseMatrix<T>&>(a).data(), static_cast<const DenseMatrix<T>&>(b).data(), a.cols(),
                    b.cols(), a.rows() == 1, b.rows() == 1);
                done = true;
            }
        });
    }
    if (done) {
        debug_trace::set_last("cpu.compare.same");
        return out;
    }
    // Two operands of one integer / real float dtype read in bulk (transposes, windows, structured
    // classes): a tile of rows of each, read and compared in the dtype. They were widened to 64
    // bits first: A == A.T int32 at n = 1024 took 16 ms, NumPy 0.36.
    if (da == b.get_data_type() && a.rows() == rows && a.cols() == cols && b.rows() == rows && b.cols() == cols &&
        da != DataType::BIT && da != DataType::FLOAT16 && !is_complex_dtype(da)) {
        visit_dtype(da, [&](auto tag) {
            using T = typename decltype(tag)::type;
            if constexpr (((std::is_integral_v<T> && !std::is_same_v<T, bool>) || std::is_floating_point_v<T>) && !is_storage_tier_element_v<T>) {
                // Float storage under real, finite factors: the stored values in bulk, the view
                // rule per element (a structural zero has the rule's value of a stored zero for
                // a finite factor, ViewValue.hpp). Through the wide tiles 2.5 T == 2.5 U of
                // float32 triangles took 0.73 ms at n = 1024, NumPy 0.28. (Two dense operands
                // in their storage layout are read in place by the next rule.)
                const std::complex<double> fa = a.get_scalar(), fb = b.get_scalar();
                auto real_finite = [](std::complex<double> f) { return f.imag() == 0.0 && std::isfinite(f.real()); };
                auto in_place = [](const MatrixBase& m) {
                    return m.get_structure() == Structure::DENSE && !m.is_transposed() && !m.is_subview() &&
                           m.cols() == m.base_cols();
                };
                const bool viewed = std::is_floating_point_v<T> && real_finite(fa) && real_finite(fb) &&
                                    (fa != std::complex<double>(1.0, 0.0) || fb != std::complex<double>(1.0, 0.0)) &&
                                    !(in_place(a) && in_place(b));
                if (!tile::bulk_readable<T>(a, viewed) || !tile::bulk_readable<T>(b, viewed)) return;
                if (!compare_same_tiles<T>(a, b, op, viewed, *out))
                    throw std::logic_error("compare: a bulk-readable operand could not be read");
                done = true;
            }
        });
        if (done) {
            debug_trace::set_last("cpu.compare.tiles");
            return out;
        }
    }
    // Two dense operands of one dtype in their storage layout (not transposed, not windows) with
    // views (factors, conjugation): each element through the view rule straight from storage, in
    // the wide type the general kernel reads (complex128, or float64 where it holds every value:
    // not int64 / uint64). The general kernel copied both operands whole first (x.conj() == y of
    // 2^20 complex128 took 27 ms, NumPy 1.8; a fresh 16 MB copy pays its page faults).
    auto layout = [&](const MatrixBase& m) {
        return m.get_structure() == Structure::DENSE && !m.is_transposed() && !m.is_subview() && m.rows() == rows &&
               m.cols() == cols && m.cols() == m.base_cols();
    };
    if (da == b.get_data_type() && da != DataType::BIT && da != DataType::INT64 && da != DataType::UINT64 &&
        layout(a) && layout(b)) {
        visit_dtype(da, [&](auto tag) {
            using T = typename decltype(tag)::type;
            if constexpr (!std::is_same_v<T, bool> && !is_storage_tier_element_v<T>) {
                const auto* ma = dynamic_cast<const DenseMatrix<T>*>(&a);
                const auto* mb = dynamic_cast<const DenseMatrix<T>*>(&b);
                if (!ma || !mb) return;
                const T* x = ma->data();
                const T* y = mb->data();
                const std::complex<double> sa = a.get_scalar(), sb = b.get_scalar();
                const bool ca = a.is_conjugated(), cb = b.is_conjugated();
                uint64_t* words = out->data();
                const uint64_t stride = out->stride_bytes() / 8;
                with_op(op, [&](auto oc) {
                    constexpr CompareOp O = decltype(oc)::value;
                    tile::row_spans(rows, cols, [&](uint64_t i, uint64_t j0, uint64_t j1) {
                        const T* xr = x + i * cols + j0;
                        const T* yr = y + i * cols + j0;
                        row_bits(words + i * stride + j0 / 64, j1 - j0, [&](uint64_t j) {
                            if constexpr (is_complex_storage_v<T>) {
                                return cmp<O>(view_value(xr[j], sa, ca), view_value(yr[j], sb, cb));
                            } else {
                                return cmp<O>(view_value(xr[j], sa, ca).real(), view_value(yr[j], sb, cb).real());
                            }
                        });
                    });
                    return 0;
                });
                done = true;
            }
        });
        if (done) {
            debug_trace::set_last("cpu.compare.views");
            return out;
        }
    }
    }  // !Unit
    if (compare_wide_tiles(a, b, op, *out)) {
        debug_trace::set_last("cpu.compare.wide_tiles");
        return out;
    }
    const MatrixBase* pa = nullptr;
    const MatrixBase* pb = nullptr;
    const auto ha = read_as(a, read_dtype(a.get_data_type()), pa);
    const auto hb = read_as(b, read_dtype(b.get_data_type()), pb);
    debug_trace::set_last("cpu.compare");
    with_read(pa->get_data_type(), [&](auto xt) {
        using X = decltype(xt);
        with_read(pb->get_data_type(), [&](auto yt) {
            using Y = decltype(yt);
            run(static_cast<const DenseMatrix<X>&>(*pa).data(), static_cast<const DenseMatrix<Y>&>(*pb).data(), pa->cols(),
                pb->cols(), pa->rows() == 1, pb->rows() == 1);
            return 0;
        });
        return 0;
    });
    return out;
}

}  // namespace pycauset
