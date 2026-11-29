// Comparisons for every dtype, structure and view (review F-128; protocol: Adding Operations).
//
//   entry:      compare(a, b, op)
//   result:     a dense bool matrix of the broadcast shape
//   normaliser: each operand read in its kind's wide dtype (convert, the shared typed reader;
//               no copy for a plain dense operand already in it): bool / signed / unsigned up to
//               32 bits -> int64, uint64 -> uint64, real floats -> float64, complex -> complex128
//   kernel:     one templated loop over the (row-broadcast) result, comparing exactly; against a
//               1 x 1 operand the matrix is read in its own dtype (compare_scalar)
#include "pycauset/math/Compare.hpp"

#include <algorithm>
#include <atomic>
#include <complex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/math/TileRead.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"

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
// switch per element kept the loops scalar; review session 10).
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
    } else if constexpr (std::is_same_v<X, std::complex<double>> || std::is_same_v<Y, std::complex<double>>) {
        const std::complex<double> u(x), v(y);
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

template <typename F>
auto with_op(CompareOp op, F&& f) {
    using C = CompareOp;
    switch (op) {
        case C::Eq: return f(std::integral_constant<C, C::Eq>{});
        case C::Ne: return f(std::integral_constant<C, C::Ne>{});
        case C::Lt: return f(std::integral_constant<C, C::Lt>{});
        case C::Le: return f(std::integral_constant<C, C::Le>{});
        case C::Gt: return f(std::integral_constant<C, C::Gt>{});
        default: return f(std::integral_constant<C, C::Ge>{});
    }
}

// k op x == x mirror(op) k (exact for every kind, NaN and the complex order included).
CompareOp mirror(CompareOp op) {
    switch (op) {
        case CompareOp::Lt: return CompareOp::Gt;
        case CompareOp::Le: return CompareOp::Ge;
        case CompareOp::Gt: return CompareOp::Lt;
        case CompareOp::Ge: return CompareOp::Le;
        default: return op;
    }
}

// Bits of one row: w[j / 64] gets bit j % 64 when f(j). Whole words, written once.
template <typename F>
inline void row_bits(uint64_t* w, uint64_t cols, F&& f) {
    for (uint64_t j0 = 0; j0 < cols; j0 += 64) {
        const uint64_t n = std::min<uint64_t>(64, cols - j0);
        uint64_t word = 0;
        for (uint64_t b = 0; b < n; ++b) word |= static_cast<uint64_t>(f(j0 + b)) << b;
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

uint64_t broadcast(uint64_t x, uint64_t y, const char* axis) {
    if (x == y || y == 1) return x;
    if (x == 1) return y;
    throw std::invalid_argument(std::string("comparison: operands could not be broadcast together (") + axis +
                                " " + std::to_string(x) + " vs " + std::to_string(y) + ")");
}

}  // namespace

static std::unique_ptr<MatrixBase> compare_dense(const MatrixBase& a, const MatrixBase& b, CompareOp op);

// The structure of a comparison (a bool triangle or diagonal), when f(0, 0) is False, i.e. the
// result is False wherever the operands' structures are zero (review session 10: the results
// were dense; (C @ C) > 0, which pairs are joined by a 2-chain, is a triangle). With a scalar
// k: f(0, k) is computed by the same comparison on a 1 x 1 zero, and the matrix operand's
// triangle or diagonal is kept. With two matrices: !=, < and > are False where both are zero (the
// sum's zero pattern: triangle with triangle or diagonal, diagonal with diagonal).
std::unique_ptr<MatrixBase> compare(const MatrixBase& a, const MatrixBase& b, CompareOp op) {
    auto out = compare_dense(a, b, op);
    using S = Structure;
    auto upper = [](const MatrixBase& m) { return m.get_structure() == S::TRIANGULAR && !m.is_transposed(); };
    auto diag_like = [](const MatrixBase& m) { return m.get_structure() == S::DIAGONAL || m.get_structure() == S::IDENTITY; };
    auto stores_diag = [&](const MatrixBase& m) {
        return diag_like(m) || (upper(m) && dynamic_cast<const TriangularMatrixBase&>(m).has_diagonal());
    };
    const bool sa = a.rows() == 1 && a.cols() == 1, sb = b.rows() == 1 && b.cols() == 1;
    S st = S::DENSE;
    bool diag = false;
    if (sa != sb) {
        const MatrixBase& m = sa ? b : a;
        if (m.rows() != m.cols() || !(upper(m) || diag_like(m))) return out;
        auto zero = ObjectFactory::create_matrix(1, 1, m.get_data_type(), S::DENSE, std::string());
        const auto f0 = sa ? compare_dense(a, *zero, op) : compare_dense(*zero, b, op);
        if (f0->get_element_as_double(0, 0) != 0.0) return out;  // f(0, k) is True: zeros become True
        st = diag_like(m) ? S::DIAGONAL : S::TRIANGULAR;
        diag = stores_diag(m);
    } else {
        if (a.rows() != a.cols() || a.rows() != b.rows() || a.cols() != b.cols()) return out;
        if (op != CompareOp::Ne && op != CompareOp::Lt && op != CompareOp::Gt) return out;
        if (diag_like(a) && diag_like(b)) st = S::DIAGONAL;
        else if ((upper(a) || diag_like(a)) && (upper(b) || diag_like(b))) st = S::TRIANGULAR;
        else return out;
        diag = stores_diag(a) || stores_diag(b);
    }
    return pack_as(*out, st, diag);
}

// A matrix against a 1 x 1 operand k, read in the matrix's own dtype (no widened copy): a bool
// matrix by its words (f(0, k) and f(1, k) decide each bit), a real one in place or a tile of rows
// at a time (n = 4000 int32 triangle > 4: 0.049 s with the widened copy, NumPy 0.008 s; review
// session 10). Null for the other cases (the general kernel).
static std::unique_ptr<MatrixBase> compare_scalar(const MatrixBase& a, const MatrixBase& b, CompareOp op) {
    const bool sa = a.rows() == 1 && a.cols() == 1, sb = b.rows() == 1 && b.cols() == 1;
    if (sa == sb) return nullptr;
    const MatrixBase& m = sa ? b : a;
    const MatrixBase& s = sa ? a : b;
    const CompareOp o = sa ? mirror(op) : op;  // m o k
    const DataType dt = m.get_data_type();
    if (is_complex_dtype(dt) || dt == DataType::FLOAT16) return nullptr;
    const MatrixBase* ps = nullptr;
    const auto hs = read_as(s, wide_dtype(s.get_data_type()), ps);
    const uint64_t rows = m.rows(), cols = m.cols();
    auto out = std::make_unique<DenseMatrix<bool>>(rows, cols, std::string());
    uint64_t* words = out->data();
    const uint64_t stride = out->stride_bytes() / 8;
    debug_trace::set_last("cpu.compare.scalar");
    with_wide(ps->get_data_type(), [&](auto kt) {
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
                if constexpr (std::is_arithmetic_v<T> && !std::is_same_v<T, bool>) {
                    std::unique_ptr<MatrixBase> h;
                    const T* x = nullptr;
                    const bool tiled = !tile::plain_dense<T>(m) && tile::bulk_readable<T>(m);
                    if (!tiled) {
                        if (!tile::plain_dense<T>(m)) h = convert(m, dt);
                        x = static_cast<const DenseMatrix<T>&>(h ? *h : m).data();
                    }
                    const uint64_t tl = std::clamp<uint64_t>(rows / 32, 1, 32);
                    std::atomic<bool> ok{true};
                    ParallelFor(0, (rows + tl - 1) / tl, [&](size_t t) {
                        const uint64_t r0 = t * tl, r1 = std::min(rows, r0 + tl);
                        std::unique_ptr<T[]> buf;
                        const T* xs = x ? x + r0 * cols : nullptr;
                        if (!xs) {
                            buf.reset(new T[(r1 - r0) * cols]);
                            if (!tile::read_tile<T>(m, r0, r1, buf.get())) { ok = false; return; }
                            xs = buf.get();
                        }
                        for (uint64_t i = r0; i < r1; ++i) {
                            const T* xr = xs + (i - r0) * cols;
                            row_bits(words + i * stride, cols, [&](uint64_t j) { return cmp<O>(xr[j], k); });
                        }
                    });
                    if (!ok) throw std::logic_error("compare: a bulk-readable operand could not be read");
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

static std::unique_ptr<MatrixBase> compare_dense(const MatrixBase& a, const MatrixBase& b, CompareOp op) {
    const uint64_t rows = broadcast(a.rows(), b.rows(), "rows");
    const uint64_t cols = broadcast(a.cols(), b.cols(), "cols");
    if (auto fast = compare_scalar(a, b, op)) return fast;
    const MatrixBase* pa = nullptr;
    const MatrixBase* pb = nullptr;
    const auto ha = read_as(a, wide_dtype(a.get_data_type()), pa);
    const auto hb = read_as(b, wide_dtype(b.get_data_type()), pb);
    auto out = std::make_unique<DenseMatrix<bool>>(rows, cols, std::string());
    debug_trace::set_last("cpu.compare");
    with_wide(pa->get_data_type(), [&](auto xt) {
        using X = decltype(xt);
        with_wide(pb->get_data_type(), [&](auto yt) {
            using Y = decltype(yt);
            const X* x = static_cast<const DenseMatrix<X>&>(*pa).data();
            const Y* y = static_cast<const DenseMatrix<Y>&>(*pb).data();
            const uint64_t ac = pa->cols(), bc = pb->cols();
            const bool ar = pa->rows() == 1, br = pb->rows() == 1, acb = ac == 1, bcb = bc == 1;
            // Rows in parallel, written as packed words (a row of a bit matrix is whole words; the
            // new storage is zero). `set` would bump the storage version per element.
            uint64_t* words = out->data();
            const uint64_t stride = out->stride_bytes() / 8;
            with_op(op, [&](auto oc) {
                constexpr CompareOp O = decltype(oc)::value;
                ParallelFor(0, rows, [&](size_t i) {
                    const X* xr = x + (ar ? 0 : i) * ac;
                    const Y* yr = y + (br ? 0 : i) * bc;
                    row_bits(words + i * stride, cols,
                             [&](uint64_t j) { return cmp<O>(xr[acb ? 0 : j], yr[bcb ? 0 : j]); });
                });
                return 0;
            });
            return 0;
        });
        return 0;
    });
    return out;
}

}  // namespace pycauset
