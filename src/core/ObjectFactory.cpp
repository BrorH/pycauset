#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"
#include "pycauset/matrix/IdentityMatrix.hpp"
#include "pycauset/matrix/DiagonalMatrix.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/matrix/SymmetricMatrix.hpp"
#include "pycauset/vector/DenseVector.hpp"
#include "pycauset/core/Float16.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include <complex>
#include <stdexcept>

namespace pycauset {

std::unique_ptr<MatrixBase> identity_matrix(uint64_t rows, uint64_t cols, DataType dtype,
                                            std::complex<double> factor, bool conjugated) {
    auto id = ObjectFactory::make({rows, cols, dtype, Structure::IDENTITY}, core::How::Placed);
    if (factor != 1.0) id->set_scalar(factor);
    if (conjugated) id->set_conjugated(true);
    return id;
}

uint64_t ObjectFactory::storage_bytes(uint64_t rows, uint64_t cols, DataType dtype, Structure mtype,
                                     const MatrixOptions& opts) {
    return storage_bytes(core::Shape{rows, cols, dtype, mtype, opts.has_diagonal});
}

uint64_t ObjectFactory::storage_bytes(const core::Shape& s) {
    const auto sized = [&](uint64_t bytes) {
        PersistentObject::refuse_too_big(s.structure, s.dtype, s.rows, s.cols);
        return bytes;
    };
    if (s.structure == Structure::VECTOR)
        return sized(visit_dtype(s.dtype, [&](auto tag) { return DenseVectorOf<typename decltype(tag)::type>::type::storage_bytes(s.rows); }));
    return sized(visit_structure(s.structure, [&](auto st) -> uint64_t {
        constexpr Structure S = decltype(st)::value;
        return visit_dtype(s.dtype, [&](auto tag) -> uint64_t {
            using T = typename decltype(tag)::type;
            if constexpr (!offered<S, T>()) throw_unsupported(S, s.dtype);
            else return ClassOf<S, T>::type::storage_bytes(s.rows, s.cols, s.has_diagonal);
        });
    }));
}

namespace {
// made() under `how`: not cleared for storage written whole.
template <typename F>
auto made_as(core::How how, const F& made) {
    if (how != core::How::Once) return made();
    const UninitializedStorage written;
    return made();
}
}  // namespace

std::unique_ptr<MatrixBase> ObjectFactory::make(const core::Shape& s, core::How how) {
    // Which (structure, dtype) pairs exist is decided by the catalogue (DTypeDispatch.hpp).
    detail::BuildArgs a;
    a.rows = s.rows, a.cols = s.cols, a.opts.has_diagonal = s.has_diagonal;
    return made_as(how, [&] { return detail::build_matrix<detail::Build::Create>(s.structure, s.dtype, a, key::New()); });
}

std::unique_ptr<VectorBase> ObjectFactory::make_vector(const core::Shape& s, core::How how) {
    return made_as(how, [&] {
        return visit_dtype(s.dtype, [&](auto tag) -> std::unique_ptr<VectorBase> {
            return std::make_unique<typename DenseVectorOf<typename decltype(tag)::type>::type>(key::New(), s.rows);
        });
    });
}

std::unique_ptr<MatrixBase> ObjectFactory::clone_matrix(
    std::shared_ptr<MemoryMapper> mapper,
    uint64_t rows,
    uint64_t cols,
    DataType dtype,
    Structure mtype,
    uint64_t seed,
    std::complex<double> scalar,
    bool is_transposed
) {
    auto mat = adopt_matrix(mtype, dtype, std::move(mapper), rows, cols);
    mat->set_seed(seed);
    mat->set_scalar(scalar);
    mat->set_transposed(is_transposed);
    return mat;
}

std::unique_ptr<MatrixBase> ObjectFactory::over(std::shared_ptr<MemoryMapper> mapper, const core::Shape& s) {
    MatrixOptions opts;
    opts.has_diagonal = s.has_diagonal;
    return adopt_matrix(s.structure, s.dtype, std::move(mapper), s.rows, s.cols, opts);
}

std::unique_ptr<VectorBase> ObjectFactory::clone_vector(
    std::shared_ptr<MemoryMapper> mapper,
    uint64_t rows,
    uint64_t cols,
    DataType dtype,
    Structure mtype,
    uint64_t seed,
    std::complex<double> scalar
) {
    (void)mtype;  // the one vector structure
    std::unique_ptr<VectorBase> vec = visit_dtype(dtype, [&](auto tag) -> std::unique_ptr<VectorBase> {
        using V = typename DenseVectorOf<typename decltype(tag)::type>::type;
        return std::make_unique<V>(rows, mapper);
    });
    if (vec) {
        vec->set_seed(seed);
        vec->set_scalar(scalar);
    }
    return vec;
}

}
