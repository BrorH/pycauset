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
#include <bit>
#include <limits>
#include <cstring>
#include <atomic>
#include <complex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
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

// Bits of one row: w[j / 64] gets bit j % 64 when f(j). Whole words, written once. A full word:
// 64 results as 0 / 1 bytes (a loop the compiler vectorizes), then eight bytes packed into eight
// bits by one multiply (byte i of v lands in bit 56 + i of v * 0x0102040810204080; little-endian
// byte order). Packing one bit at a time ran int8 a == b at 0.27x NumPy (session 11).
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

uint64_t broadcast(uint64_t x, uint64_t y, const char* axis) {
    if (x == y || y == 1) return x;
    if (x == 1) return y;
    throw std::invalid_argument(std::string("comparison: operands could not be broadcast together (") + axis +
                                " " + std::to_string(x) + " vs " + std::to_string(y) + ")");
}

}  // namespace

static std::unique_ptr<MatrixBase> compare_dense(const MatrixBase& a, const MatrixBase& b, CompareOp op);
static std::unique_ptr<MatrixBase> compare_bit_triangles(const MatrixBase& a, const MatrixBase& b, CompareOp op);

// The structure of a comparison (a bool triangle or diagonal), when f(0, 0) is False, i.e. the
// result is False wherever the operands' structures are zero (review session 10: the results
// were dense; (C @ C) > 0, which pairs are joined by a 2-chain, is a triangle). With a scalar
// k: f(0, k) is computed by the same comparison on a 1 x 1 zero, and the matrix operand's
// triangle or diagonal is kept. With two matrices: !=, < and > are False where both are zero (the
// sum's zero pattern: triangle with triangle or diagonal, diagonal with diagonal).
std::unique_ptr<MatrixBase> compare(const MatrixBase& a, const MatrixBase& b, CompareOp op) {
    if (auto t = compare_bit_triangles(a, b, op)) return t;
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
                        // An integer scalar that fits the integer dtype compares in it (exact; the
                        // mixed int8-with-int64 compare did not vectorize: int8 A >= 2 at 0.25x
                        // NumPy). One outside it gives every element the same answer.
                        if constexpr (std::is_integral_v<T> && std::is_integral_v<K>) {
                            if (std::in_range<T>(k)) {
                                const T kk = static_cast<T>(k);
                                for (uint64_t i = r0; i < r1; ++i) {
                                    const T* xr = xs + (i - r0) * cols;
                                    row_bits(words + i * stride, cols, [&](uint64_t j) { return cmp<O>(xr[j], kk); });
                                }
                            } else {
                                const bool all = cmp<O>(std::numeric_limits<T>::min(), k);
                                const uint64_t nw = (cols + 63) / 64;
                                const uint64_t tail = cols % 64 ? (uint64_t{1} << (cols % 64)) - 1 : ~uint64_t{0};
                                for (uint64_t i = r0; i < r1; ++i)
                                    for (uint64_t q = 0; q < nw; ++q)
                                        words[i * stride + q] = all ? (q + 1 == nw ? tail : ~uint64_t{0}) : 0;
                            }
                        } else {
                            for (uint64_t i = r0; i < r1; ++i) {
                                const T* xr = xs + (i - r0) * cols;
                                row_bits(words + i * stride, cols, [&](uint64_t j) { return cmp<O>(xr[j], k); });
                            }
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
static std::unique_ptr<MatrixBase> compare_bit_triangles(const MatrixBase& a, const MatrixBase& b, CompareOp op) {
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

static std::unique_ptr<MatrixBase> compare_dense(const MatrixBase& a, const MatrixBase& b, CompareOp op) {
    const uint64_t rows = broadcast(a.rows(), b.rows(), "rows");
    const uint64_t cols = broadcast(a.cols(), b.cols(), "cols");
    if (auto fast = compare_scalar(a, b, op)) return fast;
    auto whole_plain = [](const MatrixBase& m) {
        return m.get_structure() == Structure::DENSE && is_plain(m) && m.rows() == m.base_rows() &&
               m.cols() == m.base_cols();
    };
    const DataType da = a.get_data_type();
    const bool same = da == b.get_data_type() && whole_plain(a) && whole_plain(b);
    // Two bool operands of one shape (views and triangles too: C.T, causal matrices) as packed
    // bits, word by word; the others were widened to int64 (C == C at n = 4000: 22 ms, session 11).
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
            ParallelFor(0, rows, [&](size_t i) {
                const auto* xr = x + (ar ? 0 : i) * ac;
                const auto* yr = y + (br ? 0 : i) * bc;
                row_bits(words + i * stride, cols,
                         [&](uint64_t j) { return cmp<O>(xr[acb ? 0 : j], yr[bcb ? 0 : j]); });
            });
            return 0;
        });
    };
    // Two plain dense operands of one integer or real float dtype compare in their own type
    // (exact; they were widened to 64 bits first: int8 a == b 3.9 ms vs NumPy 0.16 at n = 1024).
    bool done = false;
    if (same && da != DataType::BIT && da != DataType::FLOAT16 && !is_complex_dtype(da)) {
        visit_dtype(da, [&](auto tag) {
            using T = typename decltype(tag)::type;
            if constexpr ((std::is_integral_v<T> && !std::is_same_v<T, bool>) || std::is_floating_point_v<T>) {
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
    // bits first: A == A.T int32 at n = 1024 took 16 ms, NumPy 0.36 (session 11).
    if (da == b.get_data_type() && a.rows() == rows && a.cols() == cols && b.rows() == rows && b.cols() == cols &&
        da != DataType::BIT && da != DataType::FLOAT16 && !is_complex_dtype(da)) {
        visit_dtype(da, [&](auto tag) {
            using T = typename decltype(tag)::type;
            if constexpr ((std::is_integral_v<T> && !std::is_same_v<T, bool>) || std::is_floating_point_v<T>) {
                if (!tile::bulk_readable<T>(a) || !tile::bulk_readable<T>(b)) return;
                uint64_t* words = out->data();
                const uint64_t stride = out->stride_bytes() / 8;
                const uint64_t tl = std::clamp<uint64_t>(rows / 32, 1, 32);
                std::atomic<bool> ok{true};
                with_op(op, [&](auto oc) {
                    constexpr CompareOp O = decltype(oc)::value;
                    ParallelFor(0, (rows + tl - 1) / tl, [&](size_t t) {
                        const uint64_t r0 = t * tl, r1 = std::min(rows, r0 + tl);
                        std::unique_ptr<T[]> xa(new T[(r1 - r0) * cols]), xb(new T[(r1 - r0) * cols]);
                        if (!tile::read_tile<T>(a, r0, r1, xa.get()) || !tile::read_tile<T>(b, r0, r1, xb.get())) {
                            ok = false;
                            return;
                        }
                        for (uint64_t i = r0; i < r1; ++i) {
                            const T* x = xa.get() + (i - r0) * cols;
                            const T* y = xb.get() + (i - r0) * cols;
                            row_bits(words + i * stride, cols, [&](uint64_t j) { return cmp<O>(x[j], y[j]); });
                        }
                    });
                    return 0;
                });
                if (!ok) throw std::logic_error("compare: a bulk-readable operand could not be read");
                done = true;
            }
        });
        if (done) {
            debug_trace::set_last("cpu.compare.tiles");
            return out;
        }
    }
    const MatrixBase* pa = nullptr;
    const MatrixBase* pb = nullptr;
    const auto ha = read_as(a, wide_dtype(a.get_data_type()), pa);
    const auto hb = read_as(b, wide_dtype(b.get_data_type()), pb);
    debug_trace::set_last("cpu.compare");
    with_wide(pa->get_data_type(), [&](auto xt) {
        using X = decltype(xt);
        with_wide(pb->get_data_type(), [&](auto yt) {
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
