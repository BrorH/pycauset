#pragma once

#include <memory>
#include <string>
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/vector/VectorBase.hpp"
#include "pycauset/core/StorageUtils.hpp"
#include "pycauset/core/DTypeDispatch.hpp"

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

    // The rows x cols zero matrix of `dtype` with no storage: an identity scaled by 0 (a zero block;
    // cls::zero_identity). Float, complex and integer dtypes: a bool identity holds no factor.
    static std::unique_ptr<MatrixBase> create_zero(uint64_t rows, uint64_t cols, DataType dtype);

    // The bytes create_matrix's new storage has: the class's own size rule (its storage_bytes,
    // which its constructors use), its rows' padding included (a bit row's 64 bytes, a packed
    // row's 64 bits), for a plan made before the matrix is (math/EntryPlan.hpp).
    static uint64_t storage_bytes(uint64_t rows, uint64_t cols, DataType dtype, Structure mtype,
                                  const MatrixOptions& opts = {});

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
};

}
