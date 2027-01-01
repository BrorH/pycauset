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
    // The bytes a new matrix's storage has: the class's own size rule (its storage_bytes,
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

    // A matrix of `shape` over a storage there already.
    static std::unique_ptr<MatrixBase> over(std::shared_ptr<MemoryMapper> mapper, const core::Shape& shape);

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
    friend std::unique_ptr<MatrixBase> identity_matrix(uint64_t, uint64_t, DataType, std::complex<double>, bool);  // (no storage)
    static std::unique_ptr<MatrixBase> make(const core::Shape& shape, core::How how);
    static std::unique_ptr<VectorBase> make_vector(const core::Shape& shape, core::How how);
};

// The rows x cols identity of `dtype` scaled by `factor` (then conjugated). It has no storage, so no
// plan places it. Factor 0 is the zero matrix (a zero block; cls::zero_identity): float, complex and
// integer dtypes, a bool identity holds no factor.
std::unique_ptr<MatrixBase> identity_matrix(uint64_t rows, uint64_t cols, DataType dtype,
                                            std::complex<double> factor = 1.0, bool conjugated = false);

}
