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

std::unique_ptr<VectorBase> scalar_op(const VectorBase& v, ScalarOpKind op, const ScalarArg& s) {
    auto row = as_row_matrix(v);
    return as_vector(scalar_op(*row, op, s), v.is_transposed());
}

std::unique_ptr<VectorBase> negate(const VectorBase& v) {
    auto row = as_row_matrix(v);
    return as_vector(negate(*row), v.is_transposed());
}

std::unique_ptr<VectorBase> binary_op(const VectorBase& a, const VectorBase& b, VectorBinaryOp op) {
    // A transposed vector is NumPy's (1, n), and (n,) with (1, n) broadcasts to (1, n): the result
    // is a row when either operand is (`v + w.T` and `ndarray + v.T` are (1, n)).
    const bool row = a.is_transposed() || b.is_transposed();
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
