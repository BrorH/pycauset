#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/VectorOps.hpp"

#include <complex>
#include <stdexcept>
#include <vector>
#include <string>

#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/vector/DenseVector.hpp"
#include "pycauset/vector/UnitVector.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/math/Compare.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/math/ViewValue.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "../compute/cpu/CpuKernelsCommon.hpp"  // floats_to_halves
#include <algorithm>
#include <initializer_list>

namespace pycauset {

std::unique_ptr<MatrixBase> as_row_matrix(const VectorBase& v) {
    const uint64_t n = v.size();
    if (v.get_structure() == Structure::UNIT_VECTOR) {
        // One non-zero, already through the view rule; the zeros are structural zeros under the
        // view (UnitVector::element_as_complex): `u.conj()` writes 0 - 0j, as every reader.
        const auto& u = static_cast<const UnitVector&>(v);
        auto out = ObjectFactory::create_matrix(1, n, v.get_data_type(), Structure::DENSE, "");
        const std::complex<double> z = u.active_value();
        const uint64_t k = u.get_active_index();
        const std::complex<double> z0 = u.element_as_complex(k == 0 ? (n > 1 ? 1 : 0) : 0);
        const bool signed_zero = n > 1 && (std::signbit(z0.real()) || std::signbit(z0.imag()));
        visit_matrix(*out, [&](auto& typed) {
            using E = rules::Rules<std::decay_t<decltype(typed.get(0, 0))>>;
            if constexpr (E::is_float)
                if (signed_zero)
                    for (uint64_t i = 0; i < n; ++i) typed.set(0, i, E::from_complex(z0));
            typed.set(0, k, E::from_complex(z));
        });
        return out;
    }
    return visit_dtype(v.get_data_type(), [&](auto tag) -> std::unique_ptr<MatrixBase> {
        using T = typename decltype(tag)::type;
        using M = typename DenseMatrixOf<T>::type;
        const auto& mapper = static_cast<const typename DenseVectorOf<T>::type&>(v).shared_mapper();
        std::unique_ptr<MatrixBase> out;
        if constexpr (rules::Rules<T>::is_bool) {
            // A bit-matrix row is padded to 64 bytes; vectors are too (DenseVector<bool>), but
            // check, so a short buffer is copied instead of over-read.
            const uint64_t row_bytes = (((n + 63) / 64) * 8 + 63) & ~63ULL;
            if (!mapper || mapper->get_data_size() < row_bytes) {
                auto copy = std::make_unique<DenseMatrix<bool>>(1, n, std::string());
                for (uint64_t i = 0; i < n; ++i) copy->set(0, i, v.get_element_as_double(i) != 0.0);
                return copy;
            }
        }
        out = std::make_unique<M>(1, n, mapper);
        out->set_scalar(v.get_scalar());
        out->set_conjugated(v.is_conjugated());
        return out;
    });
}

// A reduction's proxy for a unit vector (math/VectorOps.hpp): the one-hot vector of length
// min(n, 2), same dtype, factor and conjugation. Its sum, extremes and norm are the long one's
// (the zeros are exact zeros under any view, as above, and more of them change none of these),
// computed without writing n elements out (min / max / norm / sum of a 2^20 unit vector wrote
// 8-16 MB first). Null: not a unit vector, or already that short.
std::unique_ptr<VectorBase> unit_reduction_proxy(const VectorBase& v) {
    if (v.get_structure() != Structure::UNIT_VECTOR || v.size() <= 2) return nullptr;
    auto out = std::make_unique<UnitVector>(2, 0, std::string(), v.get_data_type());
    out->set_scalar(v.get_scalar());
    out->set_conjugated(v.is_conjugated());
    return out;
}

std::unique_ptr<VectorBase> as_vector(std::unique_ptr<MatrixBase> m, bool transposed) {
    const uint64_t n = m->rows() * m->cols();
    if (m->rows() != 1 && m->cols() != 1) throw std::logic_error("as_vector: result is not 1 x n");
    // Row storage maps onto a vector. A view (factor, conjugation: -v, 2 * v, 2.5 * v, v.conj())
    // stays a view, as for matrices, for every dtype but bool (a bool row has no factor): vector
    // reads go through the one view rule (integer factors wrap as NumPy's) and vector kernels
    // through the 1 x n matrix path (integer and complex_float16 views were
    // written out).
    const DataType dt = m->get_data_type();
    const bool float_like = dt != DataType::BIT;
    const bool row = m->get_structure() == Structure::DENSE && m->rows() == 1 && !m->is_transposed() && !m->is_subview();
    const bool unit_view = m->get_scalar() == std::complex<double>(1.0, 0.0) && !m->is_conjugated();
    const bool plain = row && (unit_view || float_like);
    if (!plain) {
        std::unique_ptr<MatrixBase> row = convert(*m, m->get_data_type(), Keep::Structure);  // dense, factor 1
        if (row->rows() != 1) row = convert(*row->transpose(), row->get_data_type(), Keep::Structure);
        m = std::move(row);
    }
    std::unique_ptr<VectorBase> out = visit_dtype(m->get_data_type(), [&](auto tag) -> std::unique_ptr<VectorBase> {
        using T = typename decltype(tag)::type;
        return std::make_unique<typename DenseVectorOf<T>::type>(n, m->shared_mapper());
    });
    out->set_scalar(m->get_scalar());
    out->set_conjugated(m->is_conjugated());
    out->set_transposed(transposed);
    return out;
}

// Unit vectors (one-hot) under element-wise operations: the result is one value everywhere
// but the active positions, read off the same operation on short one-hot proxies (the same
// dtype and view: the same result dtype, bounds and values, the ops being element by element).
// The n elements were written out first (two or three passes: u + w of 2^20-element unit vectors
// 0.2-0.5x NumPy). Proxies are at most 3 long, so the recursion ends there.
namespace {
std::unique_ptr<VectorBase> unit_proxy_of(const VectorBase& u, uint64_t len, uint64_t idx) {
    auto p = std::make_unique<UnitVector>(len, idx, std::string(), u.get_data_type());
    p->set_scalar(u.get_scalar());
    p->set_conjugated(u.is_conjugated());
    return p;
}
uint64_t active_of(const VectorBase& u) { return static_cast<const UnitVector&>(u).get_active_index(); }

// A dense vector of n elements, transposed or not: rp[fill] everywhere, rp[pi] at fi for each
// (pi, fi). Null when rp is not a plain dense vector of a byte-addressed dtype. (rp, from the
// proxies, is never transposed: requiring it to match sent every transposed unit vector to the
// write-out, u.T + w.T at 2^20 0.4x NumPy.)
std::unique_ptr<VectorBase> spread(const VectorBase& rp, uint64_t n, uint64_t fill,
                                   std::initializer_list<std::pair<uint64_t, uint64_t>> sets, bool transposed) {
    const DataType dt = rp.get_data_type();
    if (dt == DataType::BIT || rp.get_scalar() != std::complex<double>(1.0, 0.0) || rp.is_conjugated() ||
        rp.is_transposed())
        return nullptr;
    std::unique_ptr<VectorBase> out;
    visit_dtype(dt, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (!rules::Rules<T>::is_bool) {
            using V = typename DenseVectorOf<T>::type;
            const T* p = cls::data<T>(rp);
            if (!p) return;
            std::unique_ptr<V> o;
            {
                UninitializedStorage u;  // every element is written below
                o = std::make_unique<V>(n, std::string());
            }
            auto* d = o->data();
            const auto f = p[fill];
            ParallelForRange(0, n, [&](size_t b, size_t e) { std::fill(d + b, d + e, f); });
            for (const auto& [pi, fi] : sets) d[fi] = p[pi];
            o->set_transposed(transposed);
            out = std::move(o);
        }
    });
    if (out) debug_trace::set_last("vector.unit_spread");
    return out;
}
}  // namespace

std::unique_ptr<VectorBase> scalar_op(const VectorBase& v, ScalarOpKind op, const ScalarArg& s) {
    if (v.get_structure() == Structure::UNIT_VECTOR && v.size() > 2) {
        const auto rp = scalar_op(*unit_proxy_of(v, 2, 0), op, s);
        if (auto out = spread(*rp, v.size(), 1, {{0, active_of(v)}}, v.is_transposed())) return out;
    }
    auto row = as_row_matrix(v);
    return as_vector(scalar_op(*row, op, s), v.is_transposed());
}

std::unique_ptr<VectorBase> negate(const VectorBase& v) {
    if (v.get_structure() == Structure::UNIT_VECTOR && v.size() > 2) {
        const auto rp = negate(*unit_proxy_of(v, 2, 0));
        if (auto out = spread(*rp, v.size(), 1, {{0, active_of(v)}}, v.is_transposed())) return out;
    }
    auto row = as_row_matrix(v);
    return as_vector(negate(*row), v.is_transposed());
}

// A bool vector of n elements, transposed or not, from a 1 x len bool comparison result pr:
// pr[fill] everywhere, pr[pi] at fi for each (pi, fi); a word fill (zero padding past n). Null
// when pr is not that.
static std::unique_ptr<VectorBase> unit_spread_bits(const MatrixBase& pr, uint64_t n, uint64_t fill,
                                               std::initializer_list<std::pair<uint64_t, uint64_t>> sets, bool transposed) {
    if (pr.rows() != 1 || pr.get_data_type() != DataType::BIT) return nullptr;
    const uint64_t words = (n + 63) / 64;
    auto out = std::make_unique<DenseVector<bool>>(n, std::string());
    uint64_t* w = out->data();
    const uint64_t f = pr.get_element_as_double(0, fill) != 0.0 ? ~uint64_t{0} : 0;
    ParallelForRange(0, words, [&](size_t b, size_t e) { std::fill(w + b, w + e, f); });
    if (n % 64) w[words - 1] &= (uint64_t{1} << (n % 64)) - 1;  // padding stays zero
    for (const auto& [pi, k] : sets) {
        if (pr.get_element_as_double(0, pi) != 0.0) w[k / 64] |= uint64_t{1} << (k % 64);
        else w[k / 64] &= ~(uint64_t{1} << (k % 64));
    }
    out->set_transposed(transposed);
    debug_trace::set_last("vector.unit_compare");
    return out;
}

std::unique_ptr<VectorBase> unit_vector_compare(const VectorBase& v, const MatrixBase& other, CompareOp op) {
    // A unit vector against a scalar (1 x 1): the comparison of the length-2 proxy gives the
    // active element's bit and every other one's; the result is a word fill with the active bit
    // set or cleared. The n elements were written out first (2^20 elements: u >= k 0.37x NumPy).
    if (v.get_structure() != Structure::UNIT_VECTOR || v.size() <= 2 || other.rows() != 1 || other.cols() != 1)
        return nullptr;
    const auto pr = compare(*as_row_matrix(*unit_proxy_of(v, 2, 0)), other, op);
    if (pr->cols() != 2) return nullptr;
    return unit_spread_bits(*pr, v.size(), 1, {{0, active_of(v)}}, v.is_transposed());
}

std::unique_ptr<VectorBase> unit_vector_compare(const VectorBase& a, const VectorBase& b, CompareOp op) {
    // Two unit vectors of one length and orientation: as against a scalar, the comparison of
    // proxies of length 2 (one active index) or 3 (two) gives the bits at the active indices and
    // everywhere else (u == w at 2^20 wrote both out: 0.35x NumPy).
    if (a.get_structure() != Structure::UNIT_VECTOR || b.get_structure() != Structure::UNIT_VECTOR || a.size() != b.size() ||
        a.size() <= 3 || a.is_transposed() != b.is_transposed())
        return nullptr;
    const uint64_t ka = active_of(a), kb = active_of(b);
    if (ka == kb) {
        const auto pr = compare(*as_row_matrix(*unit_proxy_of(a, 2, 0)), *as_row_matrix(*unit_proxy_of(b, 2, 0)), op);
        return pr->cols() == 2 ? unit_spread_bits(*pr, a.size(), 1, {{0, ka}}, a.is_transposed()) : nullptr;
    }
    const auto pr = compare(*as_row_matrix(*unit_proxy_of(a, 3, 0)), *as_row_matrix(*unit_proxy_of(b, 3, 1)), op);
    return pr->cols() == 3 ? unit_spread_bits(*pr, a.size(), 2, {{0, ka}, {1, kb}}, a.is_transposed()) : nullptr;
}

std::unique_ptr<VectorBase> binary_op(const VectorBase& a, const VectorBase& b, VectorBinaryOp op) {
    // A transposed vector is NumPy's (1, n), and (n,) with (1, n) broadcasts to (1, n): the result
    // is a row when either operand is (`v + w.T` and `ndarray + v.T` are (1, n)).
    const bool row = a.is_transposed() || b.is_transposed();
    if (a.get_structure() == Structure::UNIT_VECTOR && b.get_structure() == Structure::UNIT_VECTOR &&
        a.size() == b.size() && a.size() > 3) {
        const uint64_t ka = active_of(a), kb = active_of(b);
        if (ka == kb) {
            const auto rp = binary_op(*unit_proxy_of(a, 2, 0), *unit_proxy_of(b, 2, 0), op);
            if (auto out = spread(*rp, a.size(), 1, {{0, ka}}, row)) return out;
        } else {
            const auto rp = binary_op(*unit_proxy_of(a, 3, 0), *unit_proxy_of(b, 3, 1), op);
            if (auto out = spread(*rp, a.size(), 2, {{0, ka}, {1, kb}}, row)) return out;
        }
    }
    // The 1 x n rows broadcast as matrices do: a length-1 vector with any (NumPy; it raised)
    // ; other differing lengths raise there.
    auto ra = as_row_matrix(a);
    auto rb = as_row_matrix(b);
    std::unique_ptr<MatrixBase> r;
    switch (op) {
        case VectorBinaryOp::Add: r = add(*ra, *rb); break;
        case VectorBinaryOp::Sub: r = subtract(*ra, *rb); break;
        case VectorBinaryOp::Mul: r = elementwise_multiply(*ra, *rb); break;
        case VectorBinaryOp::Div: r = elementwise_divide(*ra, *rb); break;
    }
    return as_vector(std::move(r), row);
}

// Entry: diagonal_of (protocol: Adding Operations).
//   result:     a dense vector of a's dtype (NumPy's diagonal keeps the dtype), length
//               diagonal_length(rows, cols, offset)
//   normaliser: the typed diagonal reader (ViewRead.hpp: the view rule, the antisymmetric +0
//               diagonal) in a's wide kind (int64 for bool and integers: exact; float64;
//               complex128; complex64 for complex64, its own values)
//   kernel:     the wide values converted to a's dtype (exact: they are a's values; float16 and
//               complex_float16 round once from the double they came from)
namespace {
// a + i * d for i < n, in the compute type C (NumPy's fill: `start + i * delta`).
template <typename C>
std::unique_ptr<VectorBase> linear_of(const MatrixBase& seed, uint64_t n, bool difference) {
    using R = rules::Rules<C>;
    C ab[2];
    read_rows(seed, 0, 1, ab);
    const C a = ab[0], d = difference ? R::sub(ab[1], ab[0]) : ab[1];
    std::unique_ptr<DenseVector<C>> out;
    {
        UninitializedStorage u;  // every element is written below
        out = std::make_unique<DenseVector<C>>(n, std::string());
    }
    C* p = out->data();
    ParallelBlocks(n, 1, [&](size_t i0, size_t i1) {
        for (size_t i = i0; i < i1; ++i) p[i] = R::add(a, R::mul(static_cast<C>(i), d));
    });
    return out;
}
}  // namespace

std::unique_ptr<VectorBase> linear_vector(const VectorBase& seed, uint64_t n, bool difference) {
    const DataType dt = seed.get_data_type();
    if (seed.size() != 2 || dt == DataType::BIT) throw std::invalid_argument("linear_vector: two values of a numeric dtype");
    const DataType dc = rules::float_part_bits(dt) == 16 ? rules::compute_dtype(dt) : dt;
    const auto row = as_row_matrix(seed);
    std::unique_ptr<VectorBase> out;
    debug_trace::set_last("linear_vector");
    visit_dtype_in<int8_t, int16_t, int32_t, int64_t, uint8_t, uint16_t, uint32_t, uint64_t, float, double,
                   std::complex<float>, std::complex<double>>(dc, [&](auto tag) {
        out = linear_of<typename decltype(tag)::type>(*row, n, difference);
    });
    if (dc != dt) out = as_vector(convert(*as_row_matrix(*out), dt), false);  // rounded once
    return out;
}

std::unique_ptr<VectorBase> diagonal_of(const MatrixBase& a, int64_t offset) {
    const DataType dt = a.get_data_type();
    const uint64_t n = diagonal_length(a.rows(), a.cols(), offset);
    debug_trace::set_last("diagonal");
    auto row = ObjectFactory::create_matrix(1, n, dt, Structure::DENSE, std::string());
    visit_dtype(dt, [&](auto tag) {
        using T = typename decltype(tag)::type;
        using W = std::conditional_t<is_complex_storage_v<T>, std::complex<double>,
                                     std::conditional_t<std::is_integral_v<T>, int64_t, double>>;
        // The reader's type is the dtype (the wide types, and complex64): straight into the result.
        if constexpr (std::is_same_v<T, W> || std::is_same_v<T, std::complex<float>>) {
            if (n) read_diagonal(a, offset, static_cast<DenseMatrix<T>&>(*row).data());
            return;
        }
        // The wide values: up to 2048 on the stack (a heap block of this size and its zeroing
        // cost about a microsecond of a 4 us call on Windows), not initialized: the reader
        // writes every one.
        constexpr uint64_t kStack = 2048;
        alignas(W) unsigned char stack[kStack * sizeof(W)];
        std::unique_ptr<W[]> heap(n > kStack ? new W[n] : nullptr);
        W* const buf = heap ? heap.get() : reinterpret_cast<W*>(stack);
        if (n) read_diagonal(a, offset, buf);
        if constexpr (rules::Rules<T>::is_bool) {
            // Packed a word at a time (set() per bit was 25 ns each: 30 us at n = 1024).
            uint64_t* w = static_cast<DenseMatrix<bool>&>(*row).data();
            for (uint64_t j0 = 0; j0 < n; j0 += 64) {
                uint64_t word = 0;
                const uint64_t e = std::min<uint64_t>(64, n - j0);
                for (uint64_t b = 0; b < e; ++b) word |= static_cast<uint64_t>(buf[j0 + b] != 0) << b;
                w[j0 / 64] = word;
            }
        } else {
            T* p = static_cast<DenseMatrix<T>&>(*row).data();
            if constexpr (std::is_same_v<T, float16_t> || std::is_same_v<T, complex_half>) {
                // Rounded as T(double) does (to float, then to half), the halves in bulk (F16C
                // where present; the per-element conversion was most of a complex32 diagonal).
                constexpr uint64_t kW = std::is_same_v<T, complex_half> ? 2 : 1;
                std::vector<float> f(n * kW);
                const double* src = reinterpret_cast<const double*>(buf);
                for (uint64_t k = 0; k < n * kW; ++k) f[k] = static_cast<float>(src[k]);
                cpu_detail::floats_to_halves(f.data(), reinterpret_cast<uint16_t*>(p), n * kW);
                return;
            }
            for (uint64_t j = 0; j < n; ++j) p[j] = static_cast<T>(buf[j]);  // (integers: a's own values)
        }
    });
    return as_vector(std::move(row), false);
}

}  // namespace pycauset
