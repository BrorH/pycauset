#pragma once

#include "pycauset/core/Doors.hpp"
#include "pycauset/core/Keys.hpp"

#include "pycauset/matrix/DenseMatrix.hpp"
#include <cstdint>
#include <string>
#include <memory>
#include <vector>
#include <optional>

namespace pycauset {

template <>
class DenseMatrix<bool> : public DenseMatrixBase {
public:
    // A row's bytes: its bits padded to 64 bytes (the AVX-512 width, a cache line).
    static uint64_t stride_for(uint64_t cols) { return ((cols + 7) / 8 + 63) & ~uint64_t{63}; }
    // The bytes of a new storage of this class (ObjectFactory::storage_bytes; the constructors' size).
    static uint64_t storage_bytes(uint64_t rows, uint64_t cols, bool = false) { return rows * stride_for(cols); }
    // Constructors: create a new dense bit-packed matrix.
    // If backingFile is provided, it uses disk storage.
    DenseMatrix(uint64_t n, const std::string& backingFile = "");
    DenseMatrix(uint64_t rows, uint64_t cols, const std::string& backingFile = "");

    // Constructor for loading with explicit metadata
    DenseMatrix(uint64_t n, 
                const std::string& backing_file,
                size_t offset,
                uint64_t seed,
                std::complex<double> scalar,
                bool is_transposed);

    DenseMatrix(uint64_t rows,
                uint64_t cols,
                const std::string& backing_file,
                size_t offset,
                uint64_t seed,
                std::complex<double> scalar,
                bool is_transposed);

    // Constructor for loading from existing mapper
    DenseMatrix(uint64_t n, std::shared_ptr<MemoryMapper> mapper);
    DenseMatrix(uint64_t rows, uint64_t cols, std::shared_ptr<MemoryMapper> mapper);

    // Set bit at (i, j).
    PYCAUSET_DOOR(element) void set(uint64_t i, uint64_t j, bool value, key::Element = PYCAUSET_CALLER_ELEMENT);

    // Get bit at (i, j).
    PYCAUSET_DOOR(element) bool get(uint64_t i, uint64_t j, key::Element = PYCAUSET_CALLER_ELEMENT) const;
    
    // Generic accessor
    PYCAUSET_DOOR(element) double element_as_double(uint64_t i, uint64_t j) const override;

    // Generic setter
    PYCAUSET_DOOR(element) void set_element_double(uint64_t i, uint64_t j, double value) override {
        set(i, j, value != 0.0);
    }

    // Scalar multiplication
    std::unique_ptr<MatrixBase> multiply_scalar(double factor) const override;

    std::unique_ptr<MatrixBase> multiply_scalar(int64_t factor) const override {
        return multiply_scalar(static_cast<double>(factor));
    }


    std::unique_ptr<MatrixBase> transpose() const override;

    // Bitwise inversion (NOT)

    uint64_t stride_bytes() const { return stride_bytes_; }

    // Get the raw data pointer (useful for bulk operations)
    PYCAUSET_DOOR(raw_read) const uint64_t* data(key::Read) const { return static_cast<const uint64_t*>(require_mapper()->get_data(PYCAUSET_READ)); }
    PYCAUSET_DOOR(raw_write) uint64_t* data(key::Raw) { return static_cast<uint64_t*>(require_mapper()->get_data(PYCAUSET_RAW)); }

    // Fill all logical entries with a value.
    void fill(bool value);

    // Factory method for random matrices
    static std::unique_ptr<DenseMatrix<bool>> random(uint64_t rows, uint64_t cols, double density,
                                                const std::string& backing_file = "",
                                                std::optional<uint64_t> seed = std::nullopt);

private:
    void fill_random(double density, std::optional<uint64_t> seed = std::nullopt);
    void calculate_stride();
    uint64_t stride_bytes_ = 0;
};

using DenseBitMatrix = DenseMatrix<bool>;

} // namespace pycauset
