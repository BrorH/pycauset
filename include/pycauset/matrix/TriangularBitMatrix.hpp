#pragma once

#include "pycauset/core/Doors.hpp"
#include "pycauset/core/Keys.hpp"

#include "pycauset/core/Targets.hpp"
#include <cstdint>
#include <string>
#include <memory>
#include <vector>
#include <optional>

#include "pycauset/matrix/TriangularMatrix.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"

namespace pycauset {

template <>
class TriangularMatrix<bool> : public TriangularMatrixBase {
public:
    // The bytes of a new storage of this class (ObjectFactory::storage_bytes; the constructors' size).
    static uint64_t storage_bytes(uint64_t n, uint64_t, bool has_diagonal) {
        return triangular_bytes(n, has_diagonal, 1, kRowAlignmentBits);
    }
    // Bit-packed upper triangle: strictly upper (a causal matrix) or, with has_diagonal, upper
    // including the diagonal (e.g. the reflexive closure C + I). Row i holds the bits of
    // columns first_col(i) .. n-1, padded to 64-bit words.
    TriangularMatrix(uint64_t n, const std::string& backingFile = "", bool has_diagonal = false);

    // Constructor for loading with explicit metadata
    TriangularMatrix(uint64_t n, 
                     const std::string& backing_file,
                     size_t offset,
                     uint64_t seed,
                     std::complex<double> scalar,
                     bool is_transposed,
                     bool has_diagonal = false);

    // Over existing storage; `layout`: the storage's layout, when an object over it has one.
    TriangularMatrix(uint64_t n, std::shared_ptr<MemoryMapper> mapper, bool has_diagonal = false,
                     std::shared_ptr<const TriangularLayout> layout = nullptr);

    // The same view over the same storage and layout (has_diagonal kept: the factory's generic
    // clone does not know it).
    std::unique_ptr<PersistentObject> clone() const override;

    // First stored column of row i, and the number of stored bits in it.
    uint64_t first_col(uint64_t i) const { return has_diagonal_ ? i : i + 1; }
    uint64_t row_bits(uint64_t i) const {
        const uint64_t n = base_rows();
        return first_col(i) < n ? n - first_col(i) : 0;
    }

    // Set bit at (i, j); only stored positions (j > i, or j >= i with a diagonal).
    PYCAUSET_DOOR(element) void set(uint64_t i, uint64_t j, bool value, key::Element = PYCAUSET_CALLER_ELEMENT);
    // set() for every target, all or nothing: every position and value checked before the first
    // write (a set bit outside the triangle throws set's error), the storage made unique once.
    // Value k is values[k * step] (step 0: one for all).
    PYCAUSET_DOOR(element) void set_many(const Targets& targets, const bool* values, size_t step);

    // Get bit at (i, j); 0 outside the stored triangle.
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

    // Get the raw data pointer (useful for bulk operations)
    PYCAUSET_DOOR(raw_read) const uint64_t* data(key::Read) const { return static_cast<const uint64_t*>(require_mapper()->get_data(PYCAUSET_READ)); }
    PYCAUSET_DOOR(raw_write) uint64_t* data(key::Raw) { return static_cast<uint64_t*>(require_mapper()->get_data(PYCAUSET_RAW)); }

    // Factory method for random matrices
    static std::unique_ptr<TriangularMatrix<bool>> random(uint64_t n, double density,
                                                const std::string& backing_file = "",
                                                std::optional<uint64_t> seed = std::nullopt);

private:
    void fill_random(double density, std::optional<uint64_t> seed = std::nullopt);
};

using TriangularBitMatrix = TriangularMatrix<bool>;

} // namespace pycauset
