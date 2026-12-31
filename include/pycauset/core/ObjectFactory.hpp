#pragma once

#include <memory>
#include <string>
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/vector/VectorBase.hpp"
#include "pycauset/core/StorageUtils.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/MemoryPlan.hpp"  // Shape, How

namespace pycauset {

class ObjectFactory {
public:
    // --- Matrix Creation ---
    
    // Creates a new matrix with the specified dimensions, dtype and structure
    // (`opts.has_diagonal`: triangular results that keep a diagonal).
    static std::unique_ptr<MatrixBase> create_matrix(
        uint64_t rows,
        uint64_t cols,
        DataType dtype,
        Structure mtype,
        const std::string& backing_file = "",
        const MatrixOptions& opts = {}
    );

    // The bytes create_matrix's new storage has: the class's own size rule (its storage_bytes,
    // which its constructors use), its rows' padding included (a bit row's 64 bytes, a packed
    // row's 64 bits), for a plan made before the matrix is (math/EntryPlan.hpp).
    static uint64_t storage_bytes(uint64_t rows, uint64_t cols, DataType dtype, Structure mtype,
                                  const MatrixOptions& opts = {});
    // The same for a declared storage, a vector's too.
    static uint64_t storage_bytes(const core::Shape& shape);

    // Clones a matrix (Lazy Copy / CoW) sharing the same storage
    static std::unique_ptr<MatrixBase> clone_matrix(
        std::shared_ptr<MemoryMapper> mapper,
        uint64_t rows,
        uint64_t cols,
        DataType dtype,
        Structure mtype,
        uint64_t seed = 0,
        std::complex<double> scalar = 1.0,
        bool is_transposed = false
    );

    // --- Vector Creation ---

    static std::unique_ptr<VectorBase> create_vector(
        uint64_t n, 
        DataType dtype, 
        Structure mtype, 
        const std::string& backing_file = ""
    );

    static std::unique_ptr<VectorBase> clone_vector(
        std::shared_ptr<MemoryMapper> mapper,
        uint64_t rows,
        uint64_t cols,
        DataType dtype,
        Structure mtype,
        uint64_t seed = 0,
        std::complex<double> scalar = 1.0
    );

private:
    // A storage its call declared (core::Plan::make): only the plan asks for one.
    friend class core::Stores;
    static std::unique_ptr<MatrixBase> make(const core::Shape& shape, core::How how);
    static std::unique_ptr<VectorBase> make_vector(const core::Shape& shape, core::How how);
};

// The rows x cols identity of `dtype` scaled by `factor` (then conjugated). It has no storage, so no
// plan places it. Factor 0 is the zero matrix (a zero block; cls::zero_identity): float, complex and
// integer dtypes, a bool identity holds no factor.
std::unique_ptr<MatrixBase> identity_matrix(uint64_t rows, uint64_t cols, DataType dtype,
                                            std::complex<double> factor = 1.0, bool conjugated = false);
// A 1 x 1 matrix of T's dtype holding `value`: a scalar where a matrix is expected.
template <typename T>
std::unique_ptr<MatrixBase> one_element(T value) {
    auto m = std::make_unique<DenseMatrix<T>>(1, 1, std::string());
    m->set(0, 0, value);
    return m;
}
// A vector of n values, f(i) each (an operand or a result made from values already in memory).
template <typename T, typename F>
std::unique_ptr<VectorBase> vector_of(uint64_t n, const F& f) {
    auto out = std::make_unique<DenseVector<T>>(n, std::string());
    out->fill(f);
    return out;
}

}
