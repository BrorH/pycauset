#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/BitWords.hpp"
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
#include "pycauset/core/Stored.hpp"
#include "pycauset/core/MemoryMapper.hpp"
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
            const uint64_t row_bytes = (words_of(n) * 8 + 63) & ~63ULL;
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

std::unique_ptr<VectorBase> as_vector(std::unique_ptr<MatrixBase> m) {
    const uint64_t n = m->rows() * m->cols();
    if (m->rows() != 1 && m->cols() != 1) throw std::logic_error("as_vector: result is not 1 x n");
    // Row storage maps onto a vector. A view (factor, conjugation: -v, 2 * v, 2.5 * v, v.conj())
    // stays a view, as for matrices, for every dtype but bool (a bool row has no factor): vector
    // reads go through the one view rule (integer factors wrap as NumPy's) and vector kernels
    // through the 1 x n matrix path (integer and half-precision views were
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
    return out;
}

std::unique_ptr<VectorBase> scalar_op(const VectorBase& v, ScalarOpKind op, const ScalarArg& s) {
    auto row = as_row_matrix(v);
    return as_vector(scalar_op(*row, op, s));
}

std::unique_ptr<VectorBase> negate(const VectorBase& v) {
    auto row = as_row_matrix(v);
    return as_vector(negate(*row));
}

std::unique_ptr<VectorBase> binary_op(const VectorBase& a, const VectorBase& b, VectorBinaryOp op) {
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
    return as_vector(std::move(r));
}

// Entry: diagonal_of (protocol: Adding Operations).
//   result:     a dense vector of a's dtype (NumPy's diagonal keeps the dtype), length
//               diagonal_length(rows, cols, offset)
//   normaliser: the typed diagonal reader (ViewRead.hpp: the view rule, the antisymmetric +0
//               diagonal) in the dtype itself (a bool as uint8, a half as single)
//   kernel:     none; a bool's bytes compared with 0 and a half's singles converted, once
namespace {
// a + i * d for i < n, in the compute type C (NumPy's fill: `start + i * delta`).
template <typename C>
std::unique_ptr<VectorBase> linear_of(const VectorBase& seed, uint64_t n, bool difference) {
    using R = rules::Rules<C>;
    const auto ab = vector_values<C>(seed);
    const C a = ab[0], d = difference ? R::sub(ab[1], ab[0]) : ab[1];
    std::unique_ptr<DenseVector<C>> out;
    {
        UninitializedStorage u;  // every element is written below
        out = std::make_unique<DenseVector<C>>(n, std::string());
    }
    io::write_rows<C>(*out, 1, [&](uint64_t i0, uint64_t i1, C* p) {
        for (uint64_t i = i0; i < i1; ++i) p[i - i0] = R::add(a, R::mul(static_cast<C>(i), d));
    });
    return out;
}
}  // namespace

std::unique_ptr<VectorBase> linear_vector(const VectorBase& seed, uint64_t n, bool difference) {
    const DataType dt = seed.get_data_type();
    if (seed.size() != 2 || dt == DataType::BIT) throw std::invalid_argument("linear_vector: two values of a numeric dtype");
    const DataType dc = rules::float_part_bits(dt) == 16 ? rules::compute_dtype(dt) : dt;
    std::unique_ptr<VectorBase> out;
    debug_trace::set_last("linear_vector");
    visit_dtype_in<int8_t, int16_t, int32_t, int64_t, uint8_t, uint16_t, uint32_t, uint64_t, float, double,
                   std::complex<float>, std::complex<double>>(dc, [&](auto tag) {
        out = linear_of<typename decltype(tag)::type>(seed, n, difference);
    });
    if (dc != dt) out = as_vector(convert(*as_row_matrix(*out), dt));  // rounded once
    return out;
}

std::unique_ptr<VectorBase> diagonal_of(const MatrixBase& a, int64_t offset) {
    const DataType dt = a.get_data_type();
    const uint64_t n = diagonal_length(a.rows(), a.cols(), offset);
    if (auto d = pending_product_diagonal(a, offset)) return d;  // the product stays pending (catalog 492)
    debug_trace::set_last("diagonal");
    std::unique_ptr<MatrixBase> row;
    visit_dtype(dt, [&](auto tag) {
        // Read in the dtype itself; bits and halves, which the reader has no type for, in one that
        // holds them exactly (a half under a factor: rounded to single, then to half, as T(double)
        // rounds), then converted once.
        using T = typename decltype(tag)::type;
        using R = rules::Rules<T>;
        using W = std::conditional_t<R::is_bool, uint8_t, std::conditional_t<rules::float_part_bits(MatrixTraits<T>::data_type) != 16, T,
                                     std::conditional_t<R::is_complex, std::complex<float>, float>>>;
        auto wide = std::make_unique<DenseMatrix<W>>(1, n, std::string());
        if (n) read_diagonal(a, offset, wide->data(PYCAUSET_RAW));
        if constexpr (std::is_same_v<T, W>) row = std::move(wide);
        else if constexpr (R::is_bool) row = compare(*wide, *one_element<W>(0), CompareOp::Ne);
        else row = convert(*wide, dt);
    });
    return as_vector(std::move(row));
}

}  // namespace pycauset
