#pragma once

#include "pycauset/core/Doors.hpp"
#include "pycauset/core/Keys.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/ViewValue.hpp"

#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/core/MatrixTraits.hpp"
#include "pycauset/core/StorageUtils.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/ScalarUtils.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace pycauset::io {
// Every stored element of `m` (a dense storage written whole) becomes the `width` bytes at
// `value`, put(p, len, value) storing it over len bytes, through m's stored-data object
// (core/Stored.hpp; defined in Stored.cpp).
void fill_whole(MatrixBase& m, const void* value, size_t width, void (*put)(char*, uint64_t, const void*));
}  // namespace pycauset::io

namespace pycauset {

template <typename T>
class DenseMatrix : public DenseMatrixBase {
public:
    using MatrixBase::operator=;

    // The bytes of a new storage of this class (ObjectFactory::storage_bytes; the constructors' size).
    static uint64_t storage_bytes(uint64_t rows, uint64_t cols, bool = false) { return rows * cols * sizeof(T); }

    DenseMatrix(uint64_t n, const std::string& backing_file = "")
        : DenseMatrix(n, n, backing_file) {}

    DenseMatrix(uint64_t rows, uint64_t cols, const std::string& backing_file = "")
        : DenseMatrixBase(rows, cols, pycauset::Structure::DENSE, MatrixTraits<T>::data_type) {
        const uint64_t size_in_bytes = storage_bytes(rows, cols);
        initialize_storage(size_in_bytes,
                           backing_file,
                           std::string("dense_") + pycauset::dtype_name(MatrixTraits<T>::data_type),
                           sizeof(T),
                           pycauset::Structure::DENSE,
                           MatrixTraits<T>::data_type,
                           rows,
                           cols);
    }

    DenseMatrix(uint64_t n,
                const std::string& backing_file,
                size_t offset,
                uint64_t seed,
                std::complex<double> scalar,
                bool is_transposed)
        : DenseMatrix(n, n, backing_file, offset, seed, scalar, is_transposed) {}

    DenseMatrix(uint64_t rows,
                uint64_t cols,
                const std::string& backing_file,
                size_t offset,
                uint64_t seed,
                std::complex<double> scalar,
                bool is_transposed)
        : DenseMatrixBase(rows, cols, pycauset::Structure::DENSE, MatrixTraits<T>::data_type) {
        const uint64_t size_in_bytes = storage_bytes(rows, cols);
        initialize_storage(size_in_bytes,
                           backing_file,
                           "",
                           sizeof(T),
                           pycauset::Structure::DENSE,
                           MatrixTraits<T>::data_type,
                           rows,
                           cols,
                           offset,
                           false);

        set_seed(seed);
        set_scalar(scalar);
        set_transposed(is_transposed);
    }

    DenseMatrix(uint64_t n, std::shared_ptr<MemoryMapper> mapper)
        : DenseMatrix(n, n, std::move(mapper)) {}

    DenseMatrix(uint64_t rows, uint64_t cols, std::shared_ptr<MemoryMapper> mapper)
        : DenseMatrixBase(rows, cols, std::move(mapper), pycauset::Structure::DENSE, MatrixTraits<T>::data_type) {}

    DenseMatrix(uint64_t view_rows,
                uint64_t view_cols,
                std::shared_ptr<MemoryMapper> mapper,
                uint64_t base_rows,
                uint64_t base_cols,
                uint64_t row_offset,
                uint64_t col_offset,
                uint64_t seed,
                std::complex<double> scalar,
                bool is_transposed,
                bool is_conjugated)
        : DenseMatrixBase(base_rows, base_cols, std::move(mapper), pycauset::Structure::DENSE, MatrixTraits<T>::data_type, seed, scalar, is_transposed) {
        set_view(view_rows, view_cols, row_offset, col_offset);
        set_conjugated(is_conjugated);
    }

    PYCAUSET_DOOR(element) void set(uint64_t i, uint64_t j, T value, key::Element = PYCAUSET_CALLER_ELEMENT) {
        if (i >= rows() || j >= cols()) throw std::out_of_range("Index out of bounds");
        const uint64_t storage_cols = base_cols();
        const uint64_t storage_row = row_offset() + (is_transposed() ? j : i);
        const uint64_t storage_col = col_offset() + (is_transposed() ? i : j);
        const uint64_t idx = storage_row * storage_cols + storage_col;
        const WriteRun element{idx * sizeof(T), sizeof(T), 0, 1};
        ensure_unique({&element, 1});  // (the write gate: this element)
        data(PYCAUSET_RAW)[idx] = value;
    }

    PYCAUSET_DOOR(element) void set_element_double(uint64_t i, uint64_t j, double value) override {
        set(i, j, static_cast<T>(value));
    }

    PYCAUSET_DOOR(element) T get(uint64_t i, uint64_t j, key::Element = PYCAUSET_CALLER_ELEMENT) const {
        if (i >= rows() || j >= cols()) throw std::out_of_range("Index out of bounds");
        const uint64_t storage_cols = base_cols();
        const uint64_t storage_row = row_offset() + (is_transposed() ? j : i);
        const uint64_t storage_col = col_offset() + (is_transposed() ? i : j);
        const uint64_t idx = storage_row * storage_cols + storage_col;
        return data(PYCAUSET_READ)[idx];
    }

    // Every visible element becomes `value`: the view's factor and conjugation are dropped
        // (they applied to the old values; a scaled view kept the factor and read 2x the fill).
    void fill(T value) {
        const bool full_span = !is_subview();  // (a transposition stores the same elements)
        if (full_span) ensure_unique_whole(); else ensure_unique();
        set_scalar(1.0);
        set_conjugated(false);
        if (full_span)  // through the sink (core/Stored.hpp), chunks of whole elements
            return io::fill_whole(*this, &value, sizeof(T), [](char* p, uint64_t len, const void* v) {
                T* o = reinterpret_cast<T*>(p);
                const T x = *static_cast<const T*>(v);
                for (uint64_t k = 0, e = len / sizeof(T); k < e; ++k) o[k] = x;
            });

        for (uint64_t i = 0; i < rows(); ++i) {
            for (uint64_t j = 0; j < cols(); ++j) {
                set(i, j, value);
            }
        }
    }

    void set_identity() {
        // The visible matrix (a window too): it looped over the storage's rows with logical
        // indices and threw after zeroing a window.
        if (rows() != cols()) {
            throw std::invalid_argument("Identity requires a square matrix");
        }
        fill(T(0));
        for (uint64_t i = 0; i < rows(); ++i) {
            set(i, i, T(1));
        }
    }

    PYCAUSET_DOOR(element) double element_as_double(uint64_t i, uint64_t j) const override {
        if constexpr (rules::Rules<T>::kind == rules::Kind::Complex) {
            throw std::runtime_error("Complex matrix does not support get_element_as_double; use get_element_as_complex");
        }
        // The one view rule (integer views wrap like NumPy: a complex multiply
        // here turned (inf) * 2 into inf + nan j).
        return pycauset::view_value(get(i, j), scalar_, false).real();
    }

    PYCAUSET_DOOR(element) std::complex<double> element_as_complex(uint64_t i, uint64_t j) const override {
        return pycauset::view_value(get(i, j), scalar_, is_conjugated());
    }

    PYCAUSET_DOOR(raw_write) T* data(key::Raw) { return static_cast<T*>(require_mapper()->get_data(PYCAUSET_RAW)); }
    PYCAUSET_DOOR(raw_read) const T* data(key::Read) const { return static_cast<const T*>(require_mapper()->get_data(PYCAUSET_READ)); }

    std::unique_ptr<MatrixBase> multiply_scalar(double factor) const override {
        return scaled_clone(factor);
    }

    std::unique_ptr<MatrixBase> multiply_scalar(int64_t factor) const override {
        return multiply_scalar(static_cast<double>(factor));
    }

    std::unique_ptr<MatrixBase> multiply_scalar(std::complex<double> factor) const override {
        return scaled_clone(factor);
    }



    std::unique_ptr<MatrixBase> transpose() const override {
        return transposed_clone();
    }

};

} // namespace pycauset
